use std::future::Future;
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::control::CancellationToken;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SessionLifecycleError<E = String> {
    #[error("stale epoch: expected {expected}, current {current}")]
    StaleEpoch { expected: u64, current: u64 },
    #[error("session transaction was cancelled")]
    Cancelled,
    #[error("no pending login lease")]
    NoPendingLease,
    #[error("lifecycle operation failed: {0}")]
    Execution(E),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionLease {
    pub epoch: u64,
}

struct InnerState {
    epoch: u64,
    login_cancel: Option<CancellationToken>,
    control_cancel: Option<CancellationToken>,
}

/// Thread-safe coordinator for authentication sessions and lifecycle events.
/// Guards against check-then-await races across login flows, logouts,
/// and background worker error teardowns by serializing state checks and
/// async persistence mutations under a single Tokio mutex.
#[derive(Clone)]
pub struct SessionLifecycle {
    inner: Arc<Mutex<InnerState>>,
}

impl Default for SessionLifecycle {
    fn default() -> Self {
        Self::new(0)
    }
}

impl SessionLifecycle {
    pub fn new(initial_epoch: u64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(InnerState {
                epoch: initial_epoch,
                login_cancel: None,
                control_cancel: None,
            })),
        }
    }

    /// Returns the current epoch under the lock.
    pub async fn current_epoch(&self) -> u64 {
        self.inner.lock().await.epoch
    }

    /// Atomically activates a restored session that was loaded at `expected_epoch`.
    /// Verifies that the epoch has NOT changed and that no login flow is currently pending.
    /// Cancels any previous control tasks, provisions a fresh control cancellation token,
    /// and returns (active_epoch, control_token).
    pub async fn activate_restored_session<E>(
        &self,
        expected_epoch: u64,
    ) -> Result<(u64, CancellationToken), SessionLifecycleError<E>> {
        let mut state = self.inner.lock().await;
        if state.epoch != expected_epoch {
            return Err(SessionLifecycleError::StaleEpoch {
                expected: expected_epoch,
                current: state.epoch,
            });
        }
        if state.login_cancel.is_some() {
            return Err(SessionLifecycleError::Cancelled);
        }
        if let Some(old_control) = state.control_cancel.take() {
            old_control.cancel();
        }
        let control_token = CancellationToken::default();
        state.control_cancel = Some(control_token.clone());
        Ok((state.epoch, control_token))
    }

    /// Atomically validates that the current epoch matches `expected_epoch`
    /// and executes the async mutation WHILE holding the inner state mutex.
    /// Rejects with StaleEpoch if the epoch changed, guaranteeing no check-then-await window.
    pub async fn execute_guarded_update<F, Fut, T, E>(
        &self,
        expected_epoch: u64,
        update_fn: F,
    ) -> Result<T, SessionLifecycleError<E>>
    where
        F: FnOnce(u64) -> Fut,
        Fut: Future<Output = Result<T, E>>,
    {
        let state = self.inner.lock().await;
        if state.epoch != expected_epoch {
            return Err(SessionLifecycleError::StaleEpoch {
                expected: expected_epoch,
                current: state.epoch,
            });
        }
        match update_fn(state.epoch).await {
            Ok(val) => Ok(val),
            Err(err) => Err(SessionLifecycleError::Execution(err)),
        }
    }

    /// Atomically verifies that no login attempt is currently pending (`login_cancel.is_none()`)
    /// and invokes the async snapshot closure to capture the active epoch and session fields
    /// WHILE holding the lifecycle lock.
    /// Rejects with `SessionLifecycleError::Cancelled` if a login is in-flight.
    pub async fn snapshot_active<F, Fut, T, E>(
        &self,
        snapshot_fn: F,
    ) -> Result<(u64, T), SessionLifecycleError<E>>
    where
        F: FnOnce(u64) -> Fut,
        Fut: Future<Output = Result<T, E>>,
    {
        let state = self.inner.lock().await;
        if state.login_cancel.is_some() {
            return Err(SessionLifecycleError::Cancelled);
        }
        let epoch = state.epoch;
        match snapshot_fn(epoch).await {
            Ok(val) => Ok((epoch, val)),
            Err(err) => Err(SessionLifecycleError::Execution(err)),
        }
    }

    #[cfg(test)]
    pub fn is_locked(&self) -> bool {
        self.inner.try_lock().is_err()
    }

    /// Begin a new login flow lease.
    /// Advances epoch for EVERY new login so independent flows never share an epoch.
    /// Cancels any existing in-flight login attempt as well as any active control tasks,
    /// sets up a fresh cancellation token, and returns the lease bound to the new epoch along with the token.
    pub async fn begin_login(&self) -> (SessionLease, CancellationToken) {
        let mut state = self.inner.lock().await;
        state.epoch = state.epoch.wrapping_add(1);
        if let Some(cancel) = state.login_cancel.take() {
            cancel.cancel();
        }
        if let Some(control) = state.control_cancel.take() {
            control.cancel();
        }
        let cancel = CancellationToken::default();
        state.login_cancel = Some(cancel.clone());
        let lease = SessionLease { epoch: state.epoch };
        (lease, cancel)
    }

    /// Atomically validates the lease against the current epoch, verifies the active pending lease,
    /// and executes the async commit closure WHILE the inner mutex guard remains held.
    ///
    /// If the lease epoch does not match the active epoch, or if the pending lease was already consumed,
    /// or if the login was cancelled, the commit is rejected without executing the mutation.
    ///
    /// If commit_fn fails with an Err, the pending lease is cancelled, no background control tasks
    /// are activated, and the error is propagated.
    pub async fn commit_login<F, Fut, T, E>(
        &self,
        lease: SessionLease,
        commit_fn: F,
    ) -> Result<(T, CancellationToken), SessionLifecycleError<E>>
    where
        F: FnOnce(u64) -> Fut,
        Fut: Future<Output = Result<T, E>>,
    {
        let mut state = self.inner.lock().await;
        if state.epoch != lease.epoch {
            return Err(SessionLifecycleError::StaleEpoch {
                expected: lease.epoch,
                current: state.epoch,
            });
        }
        let login_cancel = state
            .login_cancel
            .take()
            .ok_or(SessionLifecycleError::NoPendingLease)?;
        if login_cancel.cancelled() {
            return Err(SessionLifecycleError::Cancelled);
        }

        // Invoke and await async mutation while holding the inner guard
        let res = match commit_fn(state.epoch).await {
            Ok(val) => val,
            Err(err) => {
                login_cancel.cancel();
                return Err(SessionLifecycleError::Execution(err));
            }
        };

        if let Some(old_control) = state.control_cancel.take() {
            old_control.cancel();
        }
        let control_token = CancellationToken::default();
        state.control_cancel = Some(control_token.clone());
        Ok((res, control_token))
    }

    /// Validates whether the given epoch is still current under the lock.
    pub async fn validate_epoch<E>(&self, expected_epoch: u64) -> Result<(), SessionLifecycleError<E>> {
        let state = self.inner.lock().await;
        if state.epoch != expected_epoch {
            Err(SessionLifecycleError::StaleEpoch {
                expected: expected_epoch,
                current: state.epoch,
            })
        } else {
            Ok(())
        }
    }

    /// Unconditionally invalidates the session and executes async logout WHILE holding the lock.
    /// Advances epoch, cancels in-flight login attempts and active control loops,
    /// and invokes the async logout action.
    pub async fn invalidate_and_logout<F, Fut, R, E>(
        &self,
        logout_fn: F,
    ) -> Result<(u64, R), SessionLifecycleError<E>>
    where
        F: FnOnce(u64) -> Fut,
        Fut: Future<Output = Result<R, E>>,
    {
        let mut state = self.inner.lock().await;
        state.epoch = state.epoch.wrapping_add(1);
        if let Some(login_cancel) = state.login_cancel.take() {
            login_cancel.cancel();
        }
        if let Some(control_cancel) = state.control_cancel.take() {
            control_cancel.cancel();
        }
        let new_epoch = state.epoch;
        let res = match logout_fn(new_epoch).await {
            Ok(val) => val,
            Err(err) => return Err(SessionLifecycleError::Execution(err)),
        };
        Ok((new_epoch, res))
    }

    /// Conditionally invalidates an old lease/session.
    /// Used by background workers when encountering terminal auth errors.
    /// Only executes if the task's epoch matches the active epoch.
    /// The async cleanup action is executed and awaited WHILE the lock is held.
    pub async fn conditional_invalidate<F, Fut, R, E>(
        &self,
        expected_epoch: u64,
        cleanup_fn: F,
    ) -> Result<(u64, R), SessionLifecycleError<E>>
    where
        F: FnOnce(u64) -> Fut,
        Fut: Future<Output = Result<R, E>>,
    {
        let mut state = self.inner.lock().await;
        if state.epoch != expected_epoch {
            return Err(SessionLifecycleError::StaleEpoch {
                expected: expected_epoch,
                current: state.epoch,
            });
        }
        state.epoch = state.epoch.wrapping_add(1);
        if let Some(login_cancel) = state.login_cancel.take() {
            login_cancel.cancel();
        }
        if let Some(control_cancel) = state.control_cancel.take() {
            control_cancel.cancel();
        }
        let new_epoch = state.epoch;
        let res = match cleanup_fn(new_epoch).await {
            Ok(val) => val,
            Err(err) => return Err(SessionLifecycleError::Execution(err)),
        };
        Ok((new_epoch, res))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::oneshot;

    #[tokio::test]
    async fn test_stale_commit_after_logout() {
        let lifecycle = SessionLifecycle::new(10);
        let store_saved = Arc::new(AtomicBool::new(false));

        // 1. Begin login with lease (epoch advances to 11)
        let (lease, cancel) = lifecycle.begin_login().await;
        assert_eq!(lease.epoch, 11);
        assert!(!cancel.cancelled());

        // 2. User logs out before login flow finishes committing (epoch advances to 12)
        let store_cleared = Arc::new(AtomicBool::new(false));
        let store_cleared_clone = store_cleared.clone();
        let (new_epoch, _) = lifecycle
            .invalidate_and_logout(|_ep| async move {
                store_cleared_clone.store(true, Ordering::SeqCst);
                Ok::<(), String>(())
            })
            .await
            .unwrap();
        assert_eq!(new_epoch, 12);
        assert!(store_cleared.load(Ordering::SeqCst));
        assert!(cancel.cancelled(), "Logout must cancel pending login token");

        // 3. Stale login attempt tries to commit
        let store_saved_clone = store_saved.clone();
        let commit_res = lifecycle
            .commit_login(lease, |_ep| async move {
                store_saved_clone.store(true, Ordering::SeqCst);
                Ok::<(), String>(())
            })
            .await;

        assert_eq!(
            commit_res.unwrap_err(),
            SessionLifecycleError::StaleEpoch {
                expected: 11,
                current: 12
            }
        );
        assert!(
            !store_saved.load(Ordering::SeqCst),
            "Stale login commit closure must never execute"
        );
    }

    #[tokio::test]
    async fn test_old_cleanup_after_new_session() {
        let lifecycle = SessionLifecycle::new(0);

        // Session A commits (epoch 1)
        let (lease_a, _) = lifecycle.begin_login().await;
        assert_eq!(lease_a.epoch, 1);
        let (_, control_a) = lifecycle
            .commit_login(lease_a, |_| async { Ok::<(), String>(()) })
            .await
            .unwrap();
        let session_a_epoch = lease_a.epoch;
        assert!(!control_a.cancelled());

        // Later, user logs out and logs in anew -> Session B
        let _ = lifecycle
            .invalidate_and_logout(|_| async { Ok::<(), String>(()) })
            .await
            .unwrap();
        let (lease_b, _) = lifecycle.begin_login().await;
        let (_, control_b) = lifecycle
            .commit_login(lease_b, |_| async { Ok::<(), String>(()) })
            .await
            .unwrap();
        let session_b_epoch = lease_b.epoch;
        assert_eq!(session_b_epoch, 3);
        assert!(control_a.cancelled());
        assert!(!control_b.cancelled());

        // An old background task from Session A terminates with auth error and calls conditional_invalidate
        let cleanup_executed = Arc::new(AtomicBool::new(false));
        let cleanup_executed_clone = cleanup_executed.clone();
        let invalidate_res = lifecycle
            .conditional_invalidate(session_a_epoch, |_ep| async move {
                cleanup_executed_clone.store(true, Ordering::SeqCst);
                Ok::<(), String>(())
            })
            .await;

        assert_eq!(
            invalidate_res.unwrap_err(),
            SessionLifecycleError::StaleEpoch {
                expected: 1,
                current: 3
            }
        );
        assert!(
            !cleanup_executed.load(Ordering::SeqCst),
            "Old background cleanup must be rejected and not touch current session"
        );
        assert!(
            !control_b.cancelled(),
            "Session B control tasks must remain active"
        );
        assert_eq!(lifecycle.current_epoch().await, 3);
    }

    #[tokio::test]
    async fn test_pending_lease_cancellation() {
        let lifecycle = SessionLifecycle::new(5);

        // Start flow 1
        let (_lease_1, cancel_1) = lifecycle.begin_login().await;
        assert!(!cancel_1.cancelled());

        // Starting a new login flow cancels flow 1's token
        let (_lease_2, cancel_2) = lifecycle.begin_login().await;
        assert!(cancel_1.cancelled());
        assert!(!cancel_2.cancelled());

        // Explicit logout cancels flow 2's token as well
        lifecycle
            .invalidate_and_logout(|_| async { Ok::<(), String>(()) })
            .await
            .unwrap();
        assert!(cancel_2.cancelled());
    }

    #[tokio::test]
    async fn test_flow_a_to_b_without_logout_and_old_worker_rejection() {
        let lifecycle = SessionLifecycle::new(0);

        // 1. Flow A begins (advances epoch to 1)
        let (lease_a, cancel_a) = lifecycle.begin_login().await;
        assert_eq!(lease_a.epoch, 1);
        assert!(!cancel_a.cancelled());

        // 2. Flow B begins WITHOUT an explicit logout (advances epoch to 2)
        let (lease_b, cancel_b) = lifecycle.begin_login().await;
        assert_eq!(lease_b.epoch, 2);
        assert!(cancel_a.cancelled(), "Flow A's lease must be cancelled when Flow B begins");
        assert!(!cancel_b.cancelled());

        // 3. Flow B commits successfully
        let (_, control_b) = lifecycle
            .commit_login(lease_b, |_| async { Ok::<(), String>(()) })
            .await
            .unwrap();
        assert!(!control_b.cancelled());

        // 4. Stale Flow A attempts to commit -> rejected due to StaleEpoch
        let a_commit_executed = Arc::new(AtomicBool::new(false));
        let a_commit_executed_clone = a_commit_executed.clone();
        let commit_a_res = lifecycle
            .commit_login(lease_a, |_| async move {
                a_commit_executed_clone.store(true, Ordering::SeqCst);
                Ok::<(), String>(())
            })
            .await;
        assert_eq!(
            commit_a_res.unwrap_err(),
            SessionLifecycleError::StaleEpoch {
                expected: 1,
                current: 2
            }
        );
        assert!(!a_commit_executed.load(Ordering::SeqCst));

        // 5. Old worker from A attempts to conditionally invalidate -> rejected
        let a_cleanup_executed = Arc::new(AtomicBool::new(false));
        let a_cleanup_executed_clone = a_cleanup_executed.clone();
        let cleanup_a_res = lifecycle
            .conditional_invalidate(lease_a.epoch, |_| async move {
                a_cleanup_executed_clone.store(true, Ordering::SeqCst);
                Ok::<(), String>(())
            })
            .await;
        assert_eq!(
            cleanup_a_res.unwrap_err(),
            SessionLifecycleError::StaleEpoch {
                expected: 1,
                current: 2
            }
        );
        assert!(!a_cleanup_executed.load(Ordering::SeqCst));
        assert!(!control_b.cancelled(), "Session B control tasks must remain uncancelled");
    }

    #[tokio::test]
    async fn test_duplicate_commit_rejected() {
        let lifecycle = SessionLifecycle::new(0);

        let (lease, _) = lifecycle.begin_login().await;
        let commit_once = lifecycle
            .commit_login(lease, |_| async { Ok::<(), String>(()) })
            .await;
        assert!(commit_once.is_ok());

        // Second commit with identical lease must fail with NoPendingLease
        let commit_twice = lifecycle
            .commit_login(lease, |_| async { Ok::<(), String>(()) })
            .await;
        assert_eq!(commit_twice.unwrap_err(), SessionLifecycleError::NoPendingLease);
    }

    #[tokio::test]
    async fn test_commit_error_propagates_and_does_not_activate_session() {
        let lifecycle = SessionLifecycle::new(0);

        let (lease, _) = lifecycle.begin_login().await;
        let commit_err = lifecycle
            .commit_login(lease, |_| async {
                Err::<(), String>("mock disk failure".to_string())
            })
            .await;

        assert_eq!(
            commit_err.unwrap_err(),
            SessionLifecycleError::Execution("mock disk failure".to_string())
        );

        // Active pending lease was consumed/cancelled; cannot commit again
        let retry_commit = lifecycle
            .commit_login(lease, |_| async { Ok::<(), String>(()) })
            .await;
        assert_eq!(retry_commit.unwrap_err(), SessionLifecycleError::NoPendingLease);
    }

    #[tokio::test]
    async fn test_paused_async_commit_proves_mutual_exclusion_until_release() {
        let lifecycle = SessionLifecycle::new(0);
        let (lease, _) = lifecycle.begin_login().await;

        let (tx_started, rx_started) = oneshot::channel();
        let (tx_continue, rx_continue) = oneshot::channel();

        let lc_clone = lifecycle.clone();
        let commit_handle = tokio::spawn(async move {
            lc_clone
                .commit_login(lease, |_| async move {
                    tx_started.send(()).unwrap();
                    rx_continue.await.unwrap();
                    Ok::<(), String>(())
                })
                .await
        });

        // Wait until commit_fn is running and holding the lock
        rx_started.await.unwrap();
        assert!(lifecycle.is_locked(), "Inner lock must be held during async commit mutation");

        // Attempt competing action: begin_login or invalidate_and_logout
        let competing_entered = Arc::new(AtomicBool::new(false));
        let competing_entered_clone = competing_entered.clone();
        let lc_competing = lifecycle.clone();
        let competing_handle = tokio::spawn(async move {
            lc_competing.begin_login().await;
            competing_entered_clone.store(true, Ordering::SeqCst);
        });

        // Yield execution to allow competing task a chance to run
        tokio::task::yield_now().await;
        assert!(
            !competing_entered.load(Ordering::SeqCst),
            "Competing action cannot enter while async commit is in progress"
        );
        assert!(lifecycle.is_locked());

        // Allow commit to finish
        tx_continue.send(()).unwrap();
        let commit_res = commit_handle.await.unwrap();
        assert!(commit_res.is_ok());

        // Now competing action unblocks and completes
        competing_handle.await.unwrap();
        assert!(competing_entered.load(Ordering::SeqCst));
        assert!(!lifecycle.is_locked());
    }

    #[tokio::test]
    async fn test_paused_async_conditional_invalidate_proves_mutual_exclusion() {
        let lifecycle = SessionLifecycle::new(0);
        let (lease, _) = lifecycle.begin_login().await;
        let _ = lifecycle
            .commit_login(lease, |_| async { Ok::<(), String>(()) })
            .await
            .unwrap();

        let (tx_started, rx_started) = oneshot::channel();
        let (tx_continue, rx_continue) = oneshot::channel();

        let lc_clone = lifecycle.clone();
        let cleanup_handle = tokio::spawn(async move {
            lc_clone
                .conditional_invalidate(lease.epoch, |_| async move {
                    tx_started.send(()).unwrap();
                    rx_continue.await.unwrap();
                    Ok::<(), String>(())
                })
                .await
        });

        rx_started.await.unwrap();
        assert!(lifecycle.is_locked(), "Lock must be held during async cleanup");

        let competing_entered = Arc::new(AtomicBool::new(false));
        let competing_entered_clone = competing_entered.clone();
        let lc_competing = lifecycle.clone();
        let competing_handle = tokio::spawn(async move {
            lc_competing.begin_login().await;
            competing_entered_clone.store(true, Ordering::SeqCst);
        });

        tokio::task::yield_now().await;
        assert!(
            !competing_entered.load(Ordering::SeqCst),
            "Competing action cannot enter while cleanup is running"
        );

        tx_continue.send(()).unwrap();
        cleanup_handle.await.unwrap().unwrap();

        competing_handle.await.unwrap();
        assert!(competing_entered.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn test_activate_restored_session_rejects_raced_login_or_epoch_advance() {
        let lifecycle = SessionLifecycle::new(5);

        // Case 1: Restored session at stale epoch (e.g. 4) is rejected
        let res_stale = lifecycle.activate_restored_session::<String>(4).await;
        assert_eq!(
            res_stale.unwrap_err(),
            SessionLifecycleError::StaleEpoch {
                expected: 4,
                current: 5
            }
        );

        // Case 2: In-flight login is pending at the current epoch -> activation rejected with Cancelled
        let (_lease, _cancel) = lifecycle.begin_login().await; // advances epoch to 6, pending lease active
        let res_pending = lifecycle.activate_restored_session::<String>(6).await;
        assert_eq!(res_pending.unwrap_err(), SessionLifecycleError::Cancelled);

        // Case 3: Proper restore with no pending login and matching epoch
        let clean_lifecycle = SessionLifecycle::new(10);
        let res_clean = clean_lifecycle.activate_restored_session::<String>(10).await;
        assert!(res_clean.is_ok());
        let (ep, token) = res_clean.unwrap();
        assert_eq!(ep, 10);
        assert!(!token.cancelled());
    }

    #[tokio::test]
    async fn test_execute_guarded_update_rejects_stale_epoch() {
        let lifecycle = SessionLifecycle::new(1);
        let executed = Arc::new(AtomicBool::new(false));

        // Attempt update with stale epoch
        let executed_clone = executed.clone();
        let stale_res = lifecycle
            .execute_guarded_update::<_, _, (), String>(0, |_ep| async move {
                executed_clone.store(true, Ordering::SeqCst);
                Ok(())
            })
            .await;
        assert_eq!(
            stale_res.unwrap_err(),
            SessionLifecycleError::StaleEpoch {
                expected: 0,
                current: 1
            }
        );
        assert!(!executed.load(Ordering::SeqCst));

        // Update with matching epoch succeeds
        let executed_clone2 = executed.clone();
        let valid_res = lifecycle
            .execute_guarded_update::<_, _, (), String>(1, |_ep| async move {
                executed_clone2.store(true, Ordering::SeqCst);
                Ok(())
            })
            .await;
        assert!(valid_res.is_ok());
        assert!(executed.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn test_snapshot_active_succeeds_without_pending_login() {
        let lifecycle = SessionLifecycle::new(42);
        let res = lifecycle
            .snapshot_active::<_, _, (String, u32), String>(|_ep| async {
                Ok(("runner-1".to_string(), 100))
            })
            .await;
        assert!(res.is_ok());
        let (epoch, (name, val)) = res.unwrap();
        assert_eq!(epoch, 42);
        assert_eq!(name, "runner-1");
        assert_eq!(val, 100);
    }

    #[tokio::test]
    async fn test_snapshot_active_rejects_pending_login() {
        let lifecycle = SessionLifecycle::new(42);
        let (_lease, _cancel) = lifecycle.begin_login().await;

        let res = lifecycle
            .snapshot_active::<_, _, String, String>(|_ep| async {
                Ok("should not be captured".to_string())
            })
            .await;
        assert_eq!(res.unwrap_err(), SessionLifecycleError::Cancelled);
    }
}
