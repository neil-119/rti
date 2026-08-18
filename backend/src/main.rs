use std::sync::Arc;

use rti_backend::api::router;
use rti_backend::auth::make_verifier;
use rti_backend::config::Config;
use rti_backend::repo::memory::InMemoryRepository;
use rti_backend::repo::mongo::MongoRepository;
use rti_backend::repo::Repository;
use rti_backend::state::AppState;
use rti_backend::storage::Storage;

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let _ = dotenvy::dotenv();
    let config = Config::from_env();
    tracing_subscriber::fmt()
        .with_env_filter("rti_backend=info,tower_http=info")
        .init();

    let repo: Arc<dyn Repository> = match &config.mongodb_uri {
        Some(uri) => Arc::new(MongoRepository::connect(uri, &config.database_name).await?),
        None => Arc::new(InMemoryRepository::new()),
    };
    let auth = make_verifier(&config).await;
    let storage = Arc::new(Storage::new());
    let state = AppState {
        repo,
        auth,
        config: config.clone(),
        storage,
    };
    let app = router(state);
    let listener = tokio::net::TcpListener::bind(&config.bind_addr).await?;
    tracing::info!("rti-backend listening on {}", config.bind_addr);
    axum::serve(listener, app).await?;
    Ok(())
}
