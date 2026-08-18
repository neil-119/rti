use azure_identity::{DefaultAzureCredential, TokenCredentialOptions};
use azure_storage_blobs::prelude::*;
use bytes::Bytes;
use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::fs::{self, File};
use tokio::io::AsyncWriteExt;

#[derive(Clone)]
pub enum StorageBackend {
    Local { base_dir: PathBuf },
    Azure { client: ClientBuilder },
}

#[derive(Clone)]
pub struct Storage {
    backend: StorageBackend,
    container_name: String,
}

impl Storage {
    pub fn new() -> Self {
        let container_name =
            env::var("AZURE_STORAGE_CONTAINER").unwrap_or_else(|_| "rti-assets".to_string());
        if let Ok(url) = env::var("AZURE_STORAGE_URL") {
            let cred: Arc<dyn azure_core::auth::TokenCredential> = Arc::new(DefaultAzureCredential::create(TokenCredentialOptions::default()).unwrap());
            let client = ClientBuilder::new(&url, cred);
            Self {
                backend: StorageBackend::Azure { client },
                container_name,
            }
        } else {
            Self {
                backend: StorageBackend::Local {
                    base_dir: env::temp_dir(),
                },
                container_name,
            }
        }
    }

    pub async fn upload_file(
        &self,
        tenant_id: &str,
        path: &str,
        data: Bytes,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        let full_path = format!("{}/{}", tenant_id, path);

        match &self.backend {
            StorageBackend::Local { base_dir } => {
                let file_path = base_dir.join(&self.container_name).join(&full_path);
                if let Some(parent) = file_path.parent() {
                    fs::create_dir_all(parent).await?;
                }
                let mut file = File::create(&file_path).await?;
                file.write_all(&data).await?;
                Ok(format!("/api/v1/assets/{}", full_path))
            }
            StorageBackend::Azure { client } => {
                let container_client = client.clone().container_client(&self.container_name);
                let blob_client = container_client.blob_client(&full_path);
                blob_client.put_block_blob(data).await?;
                Ok(blob_client.url()?.to_string())
            }
        }
    }

    pub async fn delete_tenant_assets(
        &self,
        tenant_id: &str,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        match &self.backend {
            StorageBackend::Local { base_dir } => {
                let dir_path = base_dir.join(&self.container_name).join(tenant_id);
                let _ = fs::remove_dir_all(dir_path).await; // ignore errors if dir doesn't exist
                Ok(())
            }
            StorageBackend::Azure { client } => {
                let container_client = client.clone().container_client(&self.container_name);
                let prefix = format!("{}/", tenant_id);
                let mut stream = container_client.list_blobs().prefix(prefix).into_stream();
                use futures_util::StreamExt;
                while let Some(response) = stream.next().await {
                    let response = response?;
                    for blob in response.blobs.blobs() {
                        let blob_client = container_client.blob_client(&blob.name);
                        let _ = blob_client.delete().await;
                    }
                }
                Ok(())
            }
        }
    }
}
