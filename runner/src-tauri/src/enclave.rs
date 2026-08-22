use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use tauri::{AppHandle, Manager};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EnclaveError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("App data directory not found")]
    AppDataDirNotFound,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct AssetMetadata {
    pub id: String,
    pub byte_length: u64,
}

pub fn get_assets_dir(app: &AppHandle) -> Result<PathBuf, EnclaveError> {
    let mut path = app.path().app_data_dir().map_err(|_| EnclaveError::AppDataDirNotFound)?;
    path.push("assets");
    if !path.exists() {
        fs::create_dir_all(&path)?;
    }
    Ok(path)
}

pub fn list_assets(app: &AppHandle) -> Result<Vec<AssetMetadata>, EnclaveError> {
    let dir = get_assets_dir(app)?;
    let mut assets = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let metadata = entry.metadata()?;
        if metadata.is_file() {
            if let Some(name) = entry.file_name().to_str() {
                assets.push(AssetMetadata {
                    id: name.to_string(),
                    byte_length: metadata.len(),
                });
            }
        }
    }
    Ok(assets)
}

pub fn import_asset(app: &AppHandle, source_path: &Path) -> Result<(), EnclaveError> {
    let dir = get_assets_dir(app)?;
    if let Some(name) = source_path.file_name() {
        let dest_path = dir.join(name);
        fs::copy(source_path, dest_path)?;
    }
    Ok(())
}

pub fn get_asset_path(app: &AppHandle, id: &str) -> Result<PathBuf, EnclaveError> {
    let dir = get_assets_dir(app)?;
    Ok(dir.join(id))
}

pub fn get_standalone_asset_path(id: &str) -> Option<PathBuf> {
    if let Ok(appdata) = std::env::var("APPDATA") {
        let p = PathBuf::from(&appdata).join("ai.rti.runner").join("assets").join(id);
        if p.exists() {
            return Some(p);
        }
        let p2 = PathBuf::from(&appdata).join("com.raos.rti.runner").join("assets").join(id);
        if p2.exists() {
            return Some(p2);
        }
    }
    None
}
