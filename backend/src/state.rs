use std::sync::Arc;
use tokio::sync::broadcast;
use serde::{Serialize, Deserialize};

use crate::auth::AuthVerifier;
use crate::config::Config;
use crate::repo::Repository;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BroadcastMsg {
    pub room_id: String,
    pub target_peer: String,
    pub payload: String,
}

use std::collections::HashMap;
use tokio::sync::RwLock;

#[derive(Clone, Debug)]
pub struct SignalTicket {
    pub tenant_id: String,
    pub peer_id: String,
    pub user_uid: String,
    pub expires_at: tokio::time::Instant,
}

#[derive(Clone, Debug)]
pub struct RunnerAuthCode {
    pub user_uid: String,
    pub code_challenge: String,
    pub state: String,
    pub id_token: String,
    pub refresh_token: String,
    pub expires_at: tokio::time::Instant,
}

#[derive(Default, Debug)]
pub struct WsQuotaState {
    pub global_count: usize,
    pub tenant_counts: HashMap<String, usize>,
    pub user_counts: HashMap<String, usize>,
    pub peer_counts: HashMap<String, usize>,
}

#[derive(Clone)]
pub struct AppState {
    pub repo: Arc<dyn Repository>,
    pub auth: Arc<dyn AuthVerifier>,
    pub config: Config,
    pub signal_tx: broadcast::Sender<BroadcastMsg>,
    pub active_peers: Arc<std::sync::RwLock<HashMap<String, usize>>>,
    pub signal_tickets: Arc<RwLock<HashMap<String, SignalTicket>>>,
    pub runner_codes: Arc<RwLock<HashMap<String, RunnerAuthCode>>>,
    pub ws_quota: Arc<std::sync::Mutex<WsQuotaState>>,
}

pub const MAX_GLOBAL_WS: usize = 1000;
pub const MAX_TENANT_WS: usize = 50;
pub const MAX_USER_WS: usize = 20;
pub const MAX_PEER_WS: usize = 5;

impl AppState {
    pub fn new(repo: Arc<dyn Repository>, auth: Arc<dyn AuthVerifier>, config: Config) -> Self {
        let (signal_tx, _) = broadcast::channel(256);
        Self {
            repo,
            auth,
            config,
            signal_tx,
            active_peers: Arc::new(std::sync::RwLock::new(HashMap::new())),
            signal_tickets: Arc::new(RwLock::new(HashMap::new())),
            runner_codes: Arc::new(RwLock::new(HashMap::new())),
            ws_quota: Arc::new(std::sync::Mutex::new(WsQuotaState::default())),
        }
    }

    pub fn try_acquire_ws_slot(&self, tenant_id: &str, user_uid: &str, peer_id: &str) -> bool {
        let mut quota = self.ws_quota.lock().unwrap();
        if quota.global_count >= MAX_GLOBAL_WS {
            return false;
        }
        if quota.tenant_counts.get(tenant_id).copied().unwrap_or(0) >= MAX_TENANT_WS {
            return false;
        }
        if quota.user_counts.get(user_uid).copied().unwrap_or(0) >= MAX_USER_WS {
            return false;
        }
        if quota.peer_counts.get(peer_id).copied().unwrap_or(0) >= MAX_PEER_WS {
            return false;
        }

        quota.global_count += 1;
        *quota.tenant_counts.entry(tenant_id.to_string()).or_insert(0) += 1;
        *quota.user_counts.entry(user_uid.to_string()).or_insert(0) += 1;
        *quota.peer_counts.entry(peer_id.to_string()).or_insert(0) += 1;

        let mut peers = self.active_peers.write().unwrap();
        *peers.entry(peer_id.to_string()).or_insert(0) += 1;

        true
    }

    pub fn release_ws_slot(&self, tenant_id: &str, user_uid: &str, peer_id: &str) {
        let mut quota = self.ws_quota.lock().unwrap();
        quota.global_count = quota.global_count.saturating_sub(1);
        if let Some(cnt) = quota.tenant_counts.get_mut(tenant_id) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                quota.tenant_counts.remove(tenant_id);
            }
        }
        if let Some(cnt) = quota.user_counts.get_mut(user_uid) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                quota.user_counts.remove(user_uid);
            }
        }
        if let Some(cnt) = quota.peer_counts.get_mut(peer_id) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                quota.peer_counts.remove(peer_id);
            }
        }

        let mut peers = self.active_peers.write().unwrap();
        if let Some(cnt) = peers.get_mut(peer_id) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                peers.remove(peer_id);
            }
        }
    }
}

pub struct WsSlotLease {
    state: AppState,
    tenant_id: String,
    user_uid: String,
    peer_id: String,
    active: bool,
}

impl WsSlotLease {
    pub fn try_acquire(state: AppState, tenant_id: &str, user_uid: &str, peer_id: &str) -> Option<Self> {
        if state.try_acquire_ws_slot(tenant_id, user_uid, peer_id) {
            Some(Self {
                state,
                tenant_id: tenant_id.to_string(),
                user_uid: user_uid.to_string(),
                peer_id: peer_id.to_string(),
                active: true,
            })
        } else {
            None
        }
    }

    pub fn release(mut self) {
        if self.active {
            self.active = false;
            self.state.release_ws_slot(&self.tenant_id, &self.user_uid, &self.peer_id);
        }
    }
}

impl Drop for WsSlotLease {
    fn drop(&mut self) {
        if self.active {
            self.state.release_ws_slot(&self.tenant_id, &self.user_uid, &self.peer_id);
            self.active = false;
        }
    }
}

