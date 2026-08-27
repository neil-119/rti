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

use std::collections::HashSet;
use tokio::sync::RwLock;

#[derive(Clone)]
pub struct AppState {
    pub repo: Arc<dyn Repository>,
    pub auth: Arc<dyn AuthVerifier>,
    pub config: Config,
    pub signal_tx: broadcast::Sender<BroadcastMsg>,
    pub active_peers: Arc<RwLock<HashSet<String>>>,
}

