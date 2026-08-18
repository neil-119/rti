use std::sync::Arc;

use crate::auth::AuthVerifier;
use crate::config::Config;
use crate::repo::Repository;

#[derive(Clone)]
pub struct AppState {
    pub repo: Arc<dyn Repository>,
    pub auth: Arc<dyn AuthVerifier>,
    pub config: Config,
    pub storage: Arc<crate::storage::Storage>,
}
