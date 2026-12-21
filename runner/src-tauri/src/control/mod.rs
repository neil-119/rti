//! Control-plane polling, receipt persistence, and decoupled job execution.

pub mod executor;
pub mod inbox;
pub mod job_payload;

pub use executor::process_job;
pub use inbox::{
    poll_once, poll_until_cancelled, poll_until_cancelled_with_wakeup, post_metadata,
    CancellationToken, PollOutcome,
};
