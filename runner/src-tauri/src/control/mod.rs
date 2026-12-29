//! Control-plane polling, receipt persistence, local runner store, and decoupled job execution.

pub mod executor;
pub mod inbox;
pub mod job_payload;
pub mod local_store;

pub use executor::process_job;
pub use inbox::{
    poll_once, poll_until_cancelled, poll_until_cancelled_with_wakeup, post_metadata,
    CancellationToken, PollOutcome,
};
pub use local_store::{LocalControlPlane, LocalRunnerStore};
