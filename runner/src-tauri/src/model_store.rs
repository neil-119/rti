use std::path::{Path, PathBuf};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MINIMAX_H3_MODEL_ID: &str = "minimax-h3";
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100 * 1024 * 1024; // 100 MB max header limit

#[derive(Debug, Error)]
pub enum ModelStoreError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Unsafe model format: only .safetensors files are permitted (rejected: {0})")]
    UnsafeFormat(String),
    #[error("Model not found: {0}")]
    NotFound(String),
    #[error("Safetensors validation error: {0}")]
    Validation(String),
    #[error("Path traversal attack detected: {0}")]
    PathTraversal(String),
}

/// Represents the validated local files for a model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    pub model_id: String,
    pub directory: PathBuf,
    pub safetensor_files: Vec<PathBuf>,
    pub total_bytes: u64,
    pub is_valid: bool,
}

/// Manages and strictly validates model weights on disk.
/// Enforces RTI policy: SAFETENSORS ONLY.
pub struct ModelStore {
    root: PathBuf,
}

impl ModelStore {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn default_dir() -> PathBuf {
        if let Ok(custom) = std::env::var("RTI_MODELS_DIR") {
            PathBuf::from(custom)
        } else if std::path::Path::new("models").is_dir() {
            std::path::PathBuf::from("models")
        } else {
            std::env::temp_dir().join("rti_models")
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Sanitizes model_id to prevent directory escaping and path traversal attacks.
    pub fn sanitize_model_id(model_id: &str) -> Result<(), ModelStoreError> {
        if model_id.is_empty() {
            return Err(ModelStoreError::PathTraversal("model_id cannot be empty".to_string()));
        }
        if model_id == "." || model_id == ".." || model_id.starts_with('.') {
            return Err(ModelStoreError::PathTraversal(
                "model_id cannot be or start with '.'".to_string(),
            ));
        }
        if model_id.contains("..") || model_id.contains('/') || model_id.contains('\\') || model_id.contains(':') {
            return Err(ModelStoreError::PathTraversal(format!(
                "model_id '{}' contains invalid directory separators or traversal characters",
                model_id
            )));
        }
        if !model_id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.') {
            return Err(ModelStoreError::PathTraversal(format!(
                "model_id '{}' contains illegal characters. Only [a-zA-Z0-9-_.] allowed",
                model_id
            )));
        }
        Ok(())
    }

    /// Verifies that a file path strictly adheres to the .safetensors policy.
    /// Explicitly rejects dangerous legacy formats (.ckpt, .pt, .bin, .pth, .pickle).
    pub fn validate_safetensors_extension(path: &Path) -> Result<(), ModelStoreError> {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let lower = name.to_ascii_lowercase();

        if !lower.ends_with(".safetensors") {
            return Err(ModelStoreError::UnsafeFormat(format!(
                "Invalid extension for '{}'. RTI policy: SAFETENSORS ONLY.",
                name
            )));
        }

        // Prohibited extensions check (prevent double extensions like model.pt.safetensors or executable suffixes)
        let prohibited = [".ckpt", ".pt", ".bin", ".pth", ".pickle", ".pkl", ".onnx", ".h5", ".exe", ".dll", ".so", ".dylib", ".bat", ".sh", ".ps1"];
        let stem = &lower[..lower.len() - ".safetensors".len()];
        for bad_ext in prohibited {
            if stem.ends_with(bad_ext) {
                return Err(ModelStoreError::UnsafeFormat(format!(
                    "Rejected dangerous double-extension format '{}'.",
                    name
                )));
            }
        }

        Ok(())
    }

    /// Validates the binary header of a safetensors file according to the official spec:
    /// 1. First 8 bytes is an unsigned 64-bit integer N (little endian) specifying the JSON header size.
    /// 2. N must be reasonable (N <= 100MB and 8 + N <= total_file_size).
    /// 3. The subsequent N bytes must be valid UTF-8 JSON.
    pub fn validate_safetensors_binary_header(path: &Path) -> Result<(), ModelStoreError> {
        use std::io::Read;

        let mut file = std::fs::File::open(path)?;
        let file_len = file.metadata()?.len();

        if file_len < 8 {
            return Err(ModelStoreError::Validation(format!(
                "File too small to be valid SafeTensors ({} bytes): {}",
                file_len, path.display()
            )));
        }

        let mut header_len_buf = [0u8; 8];
        file.read_exact(&mut header_len_buf)?;
        let header_len = u64::from_le_bytes(header_len_buf);

        if header_len == 0 {
            return Err(ModelStoreError::Validation(format!(
                "SafeTensors header length is 0 in {}",
                path.display()
            )));
        }

        if header_len > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(ModelStoreError::Validation(format!(
                "SafeTensors header length exceeds 100MB limit ({} bytes) in {}",
                header_len, path.display()
            )));
        }

        if 8 + header_len > file_len {
            return Err(ModelStoreError::Validation(format!(
                "SafeTensors header length ({} bytes) extends beyond file size ({} bytes) in {}",
                header_len, file_len, path.display()
            )));
        }

        // Read and parse the JSON header to ensure valid UTF-8 and JSON structure
        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes)?;

        let header_json: serde_json::Value = serde_json::from_slice(&header_bytes)
            .map_err(|e| ModelStoreError::Validation(format!(
                "Invalid SafeTensors JSON header in {}: {}",
                path.display(), e
            )))?;

        if !header_json.is_object() {
            return Err(ModelStoreError::Validation(format!(
                "SafeTensors header root is not a JSON object in {}",
                path.display()
            )));
        }

        Ok(())
    }

    /// Natural alphanumeric comparison for shard filenames (e.g. shard-2 before shard-10).
    pub fn natural_sort_key(s: &str) -> Vec<Result<u64, String>> {
        let mut keys = Vec::new();
        let mut current_digits = String::new();
        let mut current_chars = String::new();

        for c in s.chars() {
            if c.is_ascii_digit() {
                if !current_chars.is_empty() {
                    keys.push(Err(current_chars.clone()));
                    current_chars.clear();
                }
                current_digits.push(c);
            } else {
                if !current_digits.is_empty() {
                    if let Ok(num) = current_digits.parse::<u64>() {
                        keys.push(Ok(num));
                    } else {
                        keys.push(Err(current_digits.clone()));
                    }
                    current_digits.clear();
                }
                current_chars.push(c.to_ascii_lowercase());
            }
        }

        if !current_digits.is_empty() {
            if let Ok(num) = current_digits.parse::<u64>() {
                keys.push(Ok(num));
            } else {
                keys.push(Err(current_digits));
            }
        }
        if !current_chars.is_empty() {
            keys.push(Err(current_chars));
        }

        keys
    }

    /// Scans a model directory to locate all .safetensors files and verify no unsafe files exist.
    pub fn inspect_model(&self, model_id: &str) -> Result<ModelManifest, ModelStoreError> {
        Self::sanitize_model_id(model_id)?;

        let dir = self.root.join(model_id);
        if !dir.exists() || !dir.is_dir() {
            return Err(ModelStoreError::NotFound(format!(
                "Model directory does not exist: {}",
                dir.display()
            )));
        }

        // Canonicalization check to prevent symlink and traversal escaping
        let canon_root = self.root.canonicalize().map_err(|e| {
            ModelStoreError::Validation(format!(
                "Failed to canonicalize model store root {}: {}",
                self.root.display(),
                e
            ))
        })?;
        let canon_dir = dir.canonicalize().map_err(|e| {
            ModelStoreError::Validation(format!(
                "Failed to canonicalize model directory {}: {}",
                dir.display(),
                e
            ))
        })?;
        if !canon_dir.starts_with(&canon_root) {
            return Err(ModelStoreError::PathTraversal(format!(
                "Model directory {} escapes model root {}",
                dir.display(),
                self.root.display()
            )));
        }

        let mut safetensors = Vec::new();
        let mut total_bytes = 0u64;

        let mut to_visit = vec![dir.clone()];
        while let Some(current_dir) = to_visit.pop() {
            for entry in std::fs::read_dir(&current_dir)? {
                let entry = entry?;
                let file_type = entry.file_type()?;

                // Explicitly reject symlinks to prevent planting links to external files
                if file_type.is_symlink() {
                    return Err(ModelStoreError::Validation(format!(
                        "Symlinks are prohibited in model store: {}",
                        entry.path().display()
                    )));
                }

                let path = entry.path();
                if file_type.is_dir() {
                    let canon_sub = path.canonicalize().map_err(|e| {
                        ModelStoreError::Validation(format!(
                            "Failed to canonicalize directory {}: {}",
                            path.display(),
                            e
                        ))
                    })?;
                    if !canon_sub.starts_with(&canon_root) {
                        return Err(ModelStoreError::PathTraversal(format!(
                            "Subdirectory {} escapes model root {}",
                            path.display(),
                            self.root.display()
                        )));
                    }
                    to_visit.push(path);
                } else if file_type.is_file() {
                    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if name.ends_with(".json") || name == "README.md" || name == ".gitattributes" {
                        // Allowed metadata files (e.g. config.json, model.safetensors.index.json)
                        continue;
                    }

                    // Strictly validate extension and binary SafeTensors header
                    Self::validate_safetensors_extension(&path)?;
                    Self::validate_safetensors_binary_header(&path)?;

                    total_bytes += entry.metadata()?.len();
                    safetensors.push(path);
                }
            }
        }

        if safetensors.is_empty() {
            return Err(ModelStoreError::Validation(format!(
                "No valid .safetensors weights found in {}",
                dir.display()
            )));
        }

        // Natural sort for multi-shard partitions (e.g. shard-2 before shard-10)
        safetensors.sort_by(|a, b| {
            let a_str = a.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let b_str = b.file_name().and_then(|n| n.to_str()).unwrap_or("");
            Self::natural_sort_key(a_str).cmp(&Self::natural_sort_key(b_str))
        });

        Ok(ModelManifest {
            model_id: model_id.to_string(),
            directory: dir,
            safetensor_files: safetensors,
            total_bytes,
            is_valid: true,
        })
    }

    /// Checks if a model has verified installed safetensors weights.
    pub fn is_model_installed(&self, model_id: &str) -> bool {
        self.inspect_model(model_id).map(|m| m.is_valid).unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_mock_safetensors_file(path: &Path) {
        let json_header = r#"{"__metadata__":{"format":"pt"},"weight":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}}"#;
        let header_bytes = json_header.as_bytes();
        let header_len = header_bytes.len() as u64;

        let mut buf = Vec::new();
        buf.extend_from_slice(&header_len.to_le_bytes());
        buf.extend_from_slice(header_bytes);
        buf.extend_from_slice(&[0u8; 4]); // 4 bytes of dummy float data

        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn test_path_traversal_sanitization() {
        assert!(ModelStore::sanitize_model_id("minimax-h3").is_ok());
        assert!(ModelStore::sanitize_model_id("wan-2.1").is_ok());
        assert!(ModelStore::sanitize_model_id("flux_1_schnell").is_ok());

        assert!(ModelStore::sanitize_model_id("../etc").is_err());
        assert!(ModelStore::sanitize_model_id("model/sub").is_err());
        assert!(ModelStore::sanitize_model_id("C:\\Windows").is_err());
        assert!(ModelStore::sanitize_model_id("").is_err());
        assert!(ModelStore::sanitize_model_id(".").is_err());
        assert!(ModelStore::sanitize_model_id("..").is_err());
        assert!(ModelStore::sanitize_model_id(".hidden").is_err());
    }

    #[test]
    fn test_inspect_model_canonicalization() {
        let temp = std::env::temp_dir().join(format!("test_store_{}", uuid::Uuid::new_v4()));
        let model_dir = temp.join("valid-model");
        std::fs::create_dir_all(&model_dir).unwrap();
        let valid_file = model_dir.join("weights.safetensors");
        create_mock_safetensors_file(&valid_file);

        let store = ModelStore::new(temp.clone());
        let manifest = store.inspect_model("valid-model").unwrap();
        assert_eq!(manifest.model_id, "valid-model");
        assert_eq!(manifest.safetensor_files.len(), 1);

        // Path traversal rejected
        assert!(store.inspect_model("..").is_err());
        assert!(store.inspect_model(".").is_err());

        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn test_binary_safetensors_header_validation() {
        let temp = std::env::temp_dir().join(format!("test_st_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp).unwrap();
        let valid_file = temp.join("valid.safetensors");
        create_mock_safetensors_file(&valid_file);

        assert!(ModelStore::validate_safetensors_binary_header(&valid_file).is_ok());

        // Corrupted file (not SafeTensors)
        let corrupt_file = temp.join("corrupt.safetensors");
        std::fs::write(&corrupt_file, b"PK\x03\x04corrupted_zip_data").unwrap();
        assert!(ModelStore::validate_safetensors_binary_header(&corrupt_file).is_err());

        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn test_natural_sorting() {
        let mut files = vec![
            "model-10.safetensors",
            "model-1.safetensors",
            "model-2.safetensors",
        ];
        files.sort_by(|a, b| ModelStore::natural_sort_key(a).cmp(&ModelStore::natural_sort_key(b)));
        assert_eq!(files, vec!["model-1.safetensors", "model-2.safetensors", "model-10.safetensors"]);
    }
}
