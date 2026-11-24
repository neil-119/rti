use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(feature = "desktop")]
use std::time::UNIX_EPOCH;
#[cfg(feature = "desktop")]
use tauri::{AppHandle, Manager};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EnclaveError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("App data directory not found")]
    AppDataDirNotFound,
    #[error("Invalid filename or illegal characters")]
    InvalidFilename,
    #[error("Access denied: only media files (images, videos, audio) are permitted")]
    DisallowedFileType,
    #[error("Access denied: path traversal outside of working directory")]
    PathTraversal,
    #[error("Working directory is not a valid directory")]
    InvalidDirectory,
    #[error("Asset not found")]
    NotFound,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct AssetMetadata {
    pub id: String,
    pub byte_length: u64,
    pub modified_at: Option<u64>,
    pub mime_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// Helper to get default assets directory `<app_data_dir>/assets`
#[cfg(feature = "desktop")]
pub fn get_default_assets_dir(app: &AppHandle) -> Result<PathBuf, EnclaveError> {
    let mut path = app.path().app_data_dir().map_err(|_| EnclaveError::AppDataDirNotFound)?;
    path.push("assets");
    if !path.exists() {
        fs::create_dir_all(&path)?;
    }
    Ok(path)
}

/// Retrieve the active working directory (custom if configured, otherwise default)
#[cfg(feature = "desktop")]
pub fn get_assets_dir(app: &AppHandle) -> Result<PathBuf, EnclaveError> {
    if let Ok(entry) = keyring::Entry::new("rti_runner", "working_dir") {
        if let Ok(custom_dir) = entry.get_password() {
            let custom_path = PathBuf::from(custom_dir.trim());
            if !custom_path.as_os_str().is_empty() {
                if !custom_path.exists() {
                    let _ = fs::create_dir_all(&custom_path);
                }
                if custom_path.is_dir() {
                    return Ok(custom_path);
                }
            }
        }
    }
    get_default_assets_dir(app)
}

/// Fallback / standalone enclave directory accessor without AppHandle
pub fn get_enclave_dir() -> Result<PathBuf, EnclaveError> {
    if let Ok(env_dir) = std::env::var("RTI_ENCLAVE_DIR") {
        let env_path = PathBuf::from(env_dir.trim());
        if !env_path.as_os_str().is_empty() {
            if !env_path.exists() {
                let _ = fs::create_dir_all(&env_path);
            }
            if env_path.is_dir() {
                return Ok(env_path);
            }
        }
    }
    if let Ok(entry) = keyring::Entry::new("rti_runner", "working_dir") {
        if let Ok(custom_dir) = entry.get_password() {
            let custom_path = PathBuf::from(custom_dir.trim());
            if !custom_path.as_os_str().is_empty() {
                if !custom_path.exists() {
                    let _ = fs::create_dir_all(&custom_path);
                }
                if custom_path.is_dir() {
                    return Ok(custom_path);
                }
            }
        }
    }
    let default_path = std::env::temp_dir().join("rti_assets");
    if !default_path.exists() {
        let _ = fs::create_dir_all(&default_path);
    }
    Ok(default_path)
}

/// Configure a custom working directory in the OS keyring
#[cfg(feature = "desktop")]
pub fn set_working_dir(app: &AppHandle, new_dir: &str) -> Result<PathBuf, EnclaveError> {
    let trimmed = new_dir.trim();
    if trimmed.is_empty() {
        return reset_working_dir(app);
    }
    let target = PathBuf::from(trimmed);
    if !target.exists() {
        fs::create_dir_all(&target)?;
    }
    if !target.is_dir() {
        return Err(EnclaveError::InvalidDirectory);
    }
    let canonical = target.canonicalize()?;
    if let Ok(entry) = keyring::Entry::new("rti_runner", "working_dir") {
        let _ = entry.set_password(&canonical.to_string_lossy());
    }
    Ok(canonical)
}

/// Reset working directory to default
#[cfg(feature = "desktop")]
pub fn reset_working_dir(app: &AppHandle) -> Result<PathBuf, EnclaveError> {
    if let Ok(entry) = keyring::Entry::new("rti_runner", "working_dir") {
        let _ = entry.delete_credential();
    }
    get_default_assets_dir(app)
}

/// Check if a filename is an allowed media asset (image, video, or audio)
pub fn is_allowed_media_file(filename: &str) -> bool {
    let lower = filename.to_lowercase();
    let allowed_exts = [
        // Video
        ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".flv", ".wmv", ".ts", ".3gp",
        // Image
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp", ".ico", ".tiff", ".tif", ".avif",
        // Audio
        ".mp3", ".wav", ".ogg", ".flac", ".aac", ".m4a", ".wma", ".opus", ".mka",
        // Latent continuation checkpoints (strictly .safetensors-only per RTI policy)
        ".safetensors",
    ];
    allowed_exts.iter().any(|ext| lower.ends_with(ext))
}

/// Strictly resolve and sandbox a filename inside the given working directory.
/// Rejects path traversal attempts (e.g. `..`, `/`, `\`, null bytes, absolute paths)
/// and non-media file formats.
pub fn resolve_safe_path(base_dir: &Path, file_name: &str) -> Result<PathBuf, EnclaveError> {
    let trimmed = file_name.trim();
    if trimmed.is_empty() || trimmed.len() > 255 {
        return Err(EnclaveError::InvalidFilename);
    }

    // Disallow path separator characters, traversal, or null bytes
    if trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.contains('\0')
        || trimmed.contains(':')
    {
        return Err(EnclaveError::InvalidFilename);
    }

    // Validate that the file is strictly an allowed media type
    if !is_allowed_media_file(trimmed) {
        return Err(EnclaveError::DisallowedFileType);
    }

    // Ensure base directory exists
    if !base_dir.exists() {
        fs::create_dir_all(base_dir)?;
    }
    let canonical_base = base_dir.canonicalize()?;

    let target = canonical_base.join(trimmed);

    // If target already exists, verify its canonical path is strictly inside canonical_base
    if target.exists() {
        let canonical_target = target.canonicalize()?;
        if !canonical_target.starts_with(&canonical_base) {
            return Err(EnclaveError::PathTraversal);
        }
    } else {
        // For new files, check parent
        if let Some(parent) = target.parent() {
            if let Ok(canonical_parent) = parent.canonicalize() {
                if !canonical_parent.starts_with(&canonical_base) {
                    return Err(EnclaveError::PathTraversal);
                }
            }
        }
    }

    Ok(target)
}

/// Infer MIME type from file extension
pub fn infer_mime(filename: &str) -> String {
    let lower = filename.to_lowercase();
    if lower.ends_with(".mp4") || lower.ends_with(".m4v") {
        "video/mp4".to_string()
    } else if lower.ends_with(".webm") {
        "video/webm".to_string()
    } else if lower.ends_with(".mov") {
        "video/quicktime".to_string()
    } else if lower.ends_with(".mkv") {
        "video/x-matroska".to_string()
    } else if lower.ends_with(".avi") {
        "video/x-msvideo".to_string()
    } else if lower.ends_with(".png") {
        "image/png".to_string()
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        "image/jpeg".to_string()
    } else if lower.ends_with(".gif") {
        "image/gif".to_string()
    } else if lower.ends_with(".webp") {
        "image/webp".to_string()
    } else if lower.ends_with(".svg") {
        "image/svg+xml".to_string()
    } else if lower.ends_with(".bmp") {
        "image/bmp".to_string()
    } else if lower.ends_with(".mp3") {
        "audio/mpeg".to_string()
    } else if lower.ends_with(".wav") {
        "audio/wav".to_string()
    } else if lower.ends_with(".ogg") || lower.ends_with(".opus") {
        "audio/ogg".to_string()
    } else if lower.ends_with(".flac") {
        "audio/flac".to_string()
    } else if lower.ends_with(".aac") || lower.ends_with(".m4a") {
        "audio/aac".to_string()
    } else {
        "application/octet-stream".to_string()
    }
}

#[cfg(feature = "desktop")]
pub fn list_assets(app: &AppHandle) -> Result<Vec<AssetMetadata>, EnclaveError> {
    let dir = get_assets_dir(app)?;
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut assets = Vec::new();
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let metadata = entry.metadata()?;
        if metadata.is_file() {
            if let Some(name) = entry.file_name().to_str() {
                // Skip hidden files
                if name.starts_with('.') {
                    continue;
                }
                let modified_at = metadata
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs());

                let full_path = entry.path().to_string_lossy().to_string();
                assets.push(AssetMetadata {
                    id: name.to_string(),
                    byte_length: metadata.len(),
                    modified_at,
                    mime_type: infer_mime(name),
                    path: Some(full_path),
                });
            }
        }
    }
    assets.sort_by(|a, b| b.modified_at.unwrap_or(0).cmp(&a.modified_at.unwrap_or(0)));
    Ok(assets)
}

#[cfg(feature = "desktop")]
pub fn import_asset(app: &AppHandle, source_path: &Path) -> Result<AssetMetadata, EnclaveError> {
    let dir = get_assets_dir(app)?;
    let raw_name = source_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or(EnclaveError::InvalidFilename)?;

    let dest_path = resolve_safe_path(&dir, raw_name)?;
    fs::copy(source_path, &dest_path)?;

    let meta = dest_path.metadata()?;
    let modified_at = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs());

    Ok(AssetMetadata {
        id: raw_name.to_string(),
        byte_length: meta.len(),
        modified_at,
        mime_type: infer_mime(raw_name),
        path: Some(dest_path.to_string_lossy().to_string()),
    })
}

#[cfg(feature = "desktop")]
pub fn delete_asset(app: &AppHandle, id: &str) -> Result<(), EnclaveError> {
    let dir = get_assets_dir(app)?;
    let target = resolve_safe_path(&dir, id)?;
    if !target.exists() {
        return Err(EnclaveError::NotFound);
    }
    fs::remove_file(target)?;
    Ok(())
}

#[cfg(feature = "desktop")]
pub fn save_asset_bytes(app: &AppHandle, id: &str, data: &[u8]) -> Result<AssetMetadata, EnclaveError> {
    let dir = get_assets_dir(app)?;
    let target = resolve_safe_path(&dir, id)?;
    fs::write(&target, data)?;

    let meta = target.metadata()?;
    let modified_at = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs());

    Ok(AssetMetadata {
        id: id.to_string(),
        byte_length: data.len() as u64,
        modified_at,
        mime_type: infer_mime(id),
        path: Some(target.to_string_lossy().to_string()),
    })
}

#[cfg(feature = "desktop")]
pub fn get_asset_path(app: &AppHandle, id: &str) -> Result<PathBuf, EnclaveError> {
    let dir = get_assets_dir(app)?;
    resolve_safe_path(&dir, id)
}

pub fn get_standalone_asset_path(id: &str) -> Option<PathBuf> {
    // Check if custom directory is stored in keyring
    if let Ok(entry) = keyring::Entry::new("rti_runner", "working_dir") {
        if let Ok(custom_dir) = entry.get_password() {
            let p = PathBuf::from(custom_dir.trim());
            if let Ok(safe_p) = resolve_safe_path(&p, id) {
                if safe_p.exists() {
                    return Some(safe_p);
                }
            }
        }
    }
    if let Ok(appdata) = std::env::var("APPDATA") {
        for prefix in &["ai.rti.runner", "com.raos.rti.runner", "rti-runner", "rti_runner"] {
            let p = PathBuf::from(&appdata).join(prefix).join("assets");
            if let Ok(safe_p) = resolve_safe_path(&p, id) {
                if safe_p.exists() {
                    return Some(safe_p);
                }
            }
        }
    }
    if let Ok(localappdata) = std::env::var("LOCALAPPDATA") {
        for prefix in &["ai.rti.runner", "com.raos.rti.runner", "rti-runner", "rti_runner"] {
            let p = PathBuf::from(&localappdata).join(prefix).join("assets");
            if let Ok(safe_p) = resolve_safe_path(&p, id) {
                if safe_p.exists() {
                    return Some(safe_p);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_safe_path_valid() {
        let base = std::env::temp_dir().join("rti_enclave_test_valid");
        let _ = fs::create_dir_all(&base);
        let result = resolve_safe_path(&base, "video1.mp4");
        assert!(result.is_ok());
        let p = result.unwrap();
        assert_eq!(p.file_name().unwrap(), "video1.mp4");
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn test_resolve_safe_path_rejects_traversal() {
        let base = std::env::temp_dir().join("rti_enclave_test_traversal");
        let _ = fs::create_dir_all(&base);
        assert!(matches!(
            resolve_safe_path(&base, "../etc/passwd"),
            Err(EnclaveError::InvalidFilename)
        ));
        assert!(matches!(
            resolve_safe_path(&base, "..\\windows\\system32"),
            Err(EnclaveError::InvalidFilename)
        ));
        assert!(matches!(
            resolve_safe_path(&base, "foo/bar.mp4"),
            Err(EnclaveError::InvalidFilename)
        ));
        assert!(matches!(
            resolve_safe_path(&base, "foo\\bar.mp4"),
            Err(EnclaveError::InvalidFilename)
        ));
        assert!(matches!(
            resolve_safe_path(&base, "test\0null.mp4"),
            Err(EnclaveError::InvalidFilename)
        ));
        let _ = fs::remove_dir_all(&base);
    }
}
