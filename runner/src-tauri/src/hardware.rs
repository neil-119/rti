use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SystemSpecs {
    pub gpu_name: String,
    pub gpu_vram_gb: f64,
    pub gpu_vram_formatted: String,
    pub cpu_name: String,
    pub cpu_cores: u32,
    pub ram_total_gb: f64,
    pub ram_formatted: String,
    pub disk_total_gb: f64,
    pub disk_free_gb: f64,
    pub disk_formatted: String,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ModelQuant {
    pub quant_id: String,
    pub filename: String,
    pub huggingface_repo: String,
    pub huggingface_path: String,
    pub download_url: String,
    pub precision: String,
    pub size_gb: f64,
    pub min_vram_gb: f64,
    pub is_compatible: bool,
    pub is_downloaded: bool,
    pub download_progress: Option<f64>,
    pub recommended_for: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ModelDescriptor {
    pub id: String,
    pub name: String,
    pub modality: String,
    pub author: String,
    pub description: String,
    pub quants: Vec<ModelQuant>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct PeerRunnerRole {
    pub runner_id: String,
    pub runner_name: String,
    pub gpu_name: String,
    pub vram_gb: f64,
    pub assigned_modalities: Vec<String>,
    pub active_models: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ModelCatalogResponse {
    pub specs: SystemSpecs,
    pub models: Vec<ModelDescriptor>,
    pub peer_runners: Vec<PeerRunnerRole>,
    pub pool_summary: String,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct AutoRecommendation {
    pub strategy: String,
    pub title: String,
    pub description: String,
    pub selected_models: Vec<SelectedModelPlan>,
    pub total_vram_required_gb: f64,
    pub fits_in_vram: bool,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SelectedModelPlan {
    pub model_id: String,
    pub model_name: String,
    pub modality: String,
    pub quant_id: String,
    pub filename: String,
    pub precision: String,
    pub size_gb: f64,
    pub download_url: String,
}

// Cached hardware specs to avoid repeating PowerShell/WMI calls

static CACHED_SPECS: Mutex<Option<SystemSpecs>> = Mutex::new(None);

pub fn detect_hardware(enclave_dir: &Path) -> SystemSpecs {
    if let Ok(guard) = CACHED_SPECS.lock() {
        if let Some(specs) = &*guard {
            return specs.clone();
        }
    }

    let specs = detect_hardware_internal(enclave_dir);
    if let Ok(mut guard) = CACHED_SPECS.lock() {
        *guard = Some(specs.clone());
    }
    specs
}

#[cfg(target_os = "windows")]
fn detect_gpu_windows() -> (String, f64) {
    use winreg::enums::HKEY_LOCAL_MACHINE;
    use winreg::RegKey;

    let hklm = RegKey::predef(HKEY_LOCAL_MACHINE);
    let class_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";
    let mut best_gpu = ("Integrated / Software Adapter".to_string(), 0.0);
    let mut best_vram_bytes = 0u64;

    if let Ok(class_key) = hklm.open_subkey(class_path) {
        for subkey_name in class_key.enum_keys().filter_map(|k| k.ok()) {
            if subkey_name.starts_with('0') {
                if let Ok(sub_key) = class_key.open_subkey(&subkey_name) {
                    if let Ok(desc) = sub_key.get_value::<String, _>("DriverDesc") {
                        if !desc.contains("Basic") && !desc.contains("Remote") {
                            let mut vram_bytes: Option<u64> = None;
                            if let Ok(val) = sub_key.get_value::<u64, _>("HardwareInformation.qwMemorySize") {
                                if val > 0 {
                                    vram_bytes = Some(val);
                                }
                            } else if let Ok(raw) = sub_key.get_raw_value("HardwareInformation.qwMemorySize") {
                                if raw.bytes.len() >= 8 {
                                    let val = u64::from_le_bytes(raw.bytes[0..8].try_into().unwrap_or_default());
                                    if val > 0 {
                                        vram_bytes = Some(val);
                                    }
                                }
                            }
                            if vram_bytes.is_none() {
                                if let Ok(val) = sub_key.get_value::<u32, _>("HardwareInformation.MemorySize") {
                                    if val > 0 {
                                        vram_bytes = Some(val as u64);
                                    }
                                } else if let Ok(raw) = sub_key.get_raw_value("HardwareInformation.MemorySize") {
                                    if raw.bytes.len() >= 4 {
                                        let val = u32::from_le_bytes(raw.bytes[0..4].try_into().unwrap_or_default()) as u64;
                                        if val > 0 {
                                            vram_bytes = Some(val);
                                        }
                                    }
                                }
                            }

                            let bytes = vram_bytes.unwrap_or(0);
                            let vram_gb = (bytes as f64 / 1024.0 / 1024.0 / 1024.0 * 10.0).round() / 10.0;

                            // Prefer dedicated GPU with higher VRAM (e.g. discrete RTX over integrated APU)
                            if bytes > best_vram_bytes || best_vram_bytes == 0 {
                                best_vram_bytes = bytes;
                                best_gpu = (desc, vram_gb);
                            }
                        }
                    }
                }
            }
        }
    }
    best_gpu
}

#[cfg(not(target_os = "windows"))]
fn detect_gpu_unix() -> (String, f64) {
    if let Ok(output) = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        .output()
    {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            if let Some(first_line) = stdout.lines().find(|l| !l.trim().is_empty()) {
                let mut parts = first_line.splitn(2, ',');
                let name = parts.next().map(|s| s.trim()).unwrap_or("").to_string();
                let mem_raw = parts.next().map(|s| s.trim()).unwrap_or("");
                if !name.is_empty() {
                    let vram_gb = if let Ok(mib) = mem_raw.parse::<f64>() {
                        ((mib / 1024.0) * 10.0).round() / 10.0
                    } else {
                        // Unified memory GPUs (e.g. NVIDIA GB10 / Grace-Blackwell) report [N/A]
                        detect_ram_total_gb_unix()
                    };
                    return (name, vram_gb);
                }
            }
        }
    }
    if let Ok(content) = std::fs::read_to_string("/sys/class/drm/card0/device/mem_info_vram_total") {
        if let Ok(bytes) = content.trim().parse::<f64>() {
            let vram_gb = (bytes / 1024.0 / 1024.0 / 1024.0 * 10.0).round() / 10.0;
            return ("AMD Radeon GPU (ROCm/DRM)".to_string(), vram_gb);
        }
    }
    ("Integrated / Software Adapter".to_string(), 0.0)
}

#[cfg(target_os = "windows")]
fn detect_cpu_name_windows() -> String {
    use winreg::enums::HKEY_LOCAL_MACHINE;
    use winreg::RegKey;

    let hklm = RegKey::predef(HKEY_LOCAL_MACHINE);
    if let Ok(cpu_key) = hklm.open_subkey(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") {
        if let Ok(name) = cpu_key.get_value::<String, _>("ProcessorNameString") {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    "Multi-Core Processor".to_string()
}

#[cfg(not(target_os = "windows"))]
fn detect_cpu_name_unix() -> String {
    if let Ok(content) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in content.lines() {
            if line.starts_with("model name") {
                if let Some((_, val)) = line.split_once(':') {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        return trimmed.to_string();
                    }
                }
            }
        }
    }
    "Multi-Core Processor".to_string()
}

#[cfg(target_os = "windows")]
fn detect_ram_total_gb_windows() -> f64 {
    #[allow(non_snake_case)]
    #[repr(C)]
    struct MEMORYSTATUSEX {
        dwLength: u32,
        dwMemoryLoad: u32,
        ullTotalPhys: u64,
        ullAvailPhys: u64,
        ullTotalPageFile: u64,
        ullAvailPageFile: u64,
        ullTotalVirtual: u64,
        ullAvailVirtual: u64,
        ullAvailExtendedVirtual: u64,
    }

    extern "system" {
        fn GlobalMemoryStatusEx(lpBuffer: *mut MEMORYSTATUSEX) -> i32;
    }

    let mut status = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        dwMemoryLoad: 0,
        ullTotalPhys: 0,
        ullAvailPhys: 0,
        ullTotalPageFile: 0,
        ullAvailPageFile: 0,
        ullTotalVirtual: 0,
        ullAvailVirtual: 0,
        ullAvailExtendedVirtual: 0,
    };

    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok != 0 && status.ullTotalPhys > 0 {
        ((status.ullTotalPhys as f64 / 1024.0 / 1024.0 / 1024.0) * 10.0).round() / 10.0
    } else {
        0.0
    }
}

#[cfg(not(target_os = "windows"))]
fn detect_ram_total_gb_unix() -> f64 {
    if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
        for line in content.lines() {
            if line.starts_with("MemTotal:") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    if let Ok(kb) = parts[1].parse::<f64>() {
                        return (kb / 1024.0 / 1024.0 * 10.0).round() / 10.0;
                    }
                }
            }
        }
    }
    0.0
}

#[cfg(target_os = "windows")]
fn detect_disk_windows(enclave_dir: &Path) -> (f64, f64) {
    let canon = enclave_dir.canonicalize().unwrap_or_else(|_| enclave_dir.to_path_buf());
    let path_str = canon.to_string_lossy().trim_start_matches(r"\\?\").to_string();
    let mut wide: Vec<u16> = path_str.encode_utf16().collect();
    wide.push(0);

    extern "system" {
        fn GetDiskFreeSpaceExW(
            lpDirectoryName: *const u16,
            lpFreeBytesAvailableToCaller: *mut u64,
            lpTotalNumberOfBytes: *mut u64,
            lpTotalNumberOfFreeBytes: *mut u64,
        ) -> i32;
    }

    let mut free_caller: u64 = 0;
    let mut total: u64 = 0;
    let mut free_total: u64 = 0;

    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free_caller,
            &mut total,
            &mut free_total,
        )
    };

    if ok != 0 && total > 0 {
        let total_gb = ((total as f64 / 1024.0 / 1024.0 / 1024.0) * 10.0).round() / 10.0;
        let free_gb = ((free_caller as f64 / 1024.0 / 1024.0 / 1024.0) * 10.0).round() / 10.0;
        (total_gb, free_gb)
    } else {
        (0.0, 0.0)
    }
}

#[cfg(not(target_os = "windows"))]
fn detect_disk_unix(_enclave_dir: &Path) -> (f64, f64) {
    (0.0, 0.0)
}

fn detect_hardware_internal(enclave_dir: &Path) -> SystemSpecs {
    #[cfg(target_os = "windows")]
    let (gpu_name, gpu_vram_gb) = detect_gpu_windows();
    #[cfg(not(target_os = "windows"))]
    let (gpu_name, gpu_vram_gb) = detect_gpu_unix();

    let cpu_cores = std::thread::available_parallelism().map(|p| p.get() as u32).unwrap_or(8);
    #[cfg(target_os = "windows")]
    let cpu_name = detect_cpu_name_windows();
    #[cfg(not(target_os = "windows"))]
    let cpu_name = detect_cpu_name_unix();

    #[cfg(target_os = "windows")]
    let ram_total_gb = detect_ram_total_gb_windows();
    #[cfg(not(target_os = "windows"))]
    let ram_total_gb = detect_ram_total_gb_unix();

    #[cfg(target_os = "windows")]
    let (disk_total_gb, disk_free_gb) = detect_disk_windows(enclave_dir);
    #[cfg(not(target_os = "windows"))]
    let (disk_total_gb, disk_free_gb) = detect_disk_unix(enclave_dir);

    let ram_formatted = if ram_total_gb > 0.0 {
        format!("{:.1} GB RAM", ram_total_gb)
    } else {
        "Unknown RAM".to_string()
    };

    let disk_formatted = if disk_total_gb > 0.0 {
        format!("{:.0} GB free of {:.0} GB", disk_free_gb, disk_total_gb)
    } else {
        "Unknown Disk".to_string()
    };

    SystemSpecs {
        gpu_name: gpu_name.clone(),
        gpu_vram_gb,
        gpu_vram_formatted: format!("{:.1} GB VRAM", gpu_vram_gb),
        cpu_name,
        cpu_cores,
        ram_total_gb,
        ram_formatted,
        disk_total_gb,
        disk_free_gb,
        disk_formatted,
    }
}

pub fn get_models_directory(enclave_dir: &Path) -> PathBuf {
    let dir = enclave_dir.join("models");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn check_model_downloaded(model_id: &str, filename: &str, models_dir: &Path) -> bool {
    if crate::model_store::ModelStore::sanitize_model_id(model_id).is_err() {
        return false;
    }
    if models_dir.join(filename).exists() {
        return true;
    }
    let default_dir = crate::model_store::ModelStore::default_dir();
    if default_dir.join(filename).exists() || default_dir.join(model_id).join(filename).exists() {
        return true;
    }
    if std::path::PathBuf::from(r"c:\repos\rti\models").join(model_id).join(filename).exists() {
        return true;
    }
    if std::path::PathBuf::from(r"c:\repos\rti\models\minimax-h3").join(filename).exists() {
        return true;
    }
    if std::path::PathBuf::from(r"c:\repos\rti\models\wan-2.1").join(filename).exists() {
        return true;
    }
    if std::path::PathBuf::from(r"c:\repos\rti\models\ltx-video").join(filename).exists() {
        return true;
    }
    if std::path::PathBuf::from(r"c:\repos\rti\test_models").join(model_id).join(filename).exists() {
        return true;
    }
    false
}

pub fn get_model_catalog(specs: &SystemSpecs, enclave_dir: &Path) -> ModelCatalogResponse {
    let _models_dir = get_models_directory(enclave_dir);

    // MiniMax-H3 Quants (Comfy-Org/MiniMax-H3)
    let minimax_quants = vec![
        ModelQuant {
            quant_id: "fl2va_pruned_w6a8".to_string(),
            filename: "minimax_h3_fl2va_pruned_w6a8.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors".to_string(),
            precision: "W6A8 (Efficient Quant)".to_string(),
            size_gb: 14.88,
            min_vram_gb: 16.0,
            is_compatible: specs.gpu_vram_gb >= 16.0,
            is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_w6a8.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_w6a8.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("parallelism".to_string()),
        },
        ModelQuant {
            quant_id: "fl2va_pruned_fp8_scaled".to_string(),
            filename: "minimax_h3_fl2va_pruned_fp8_scaled.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors".to_string(),
            precision: "FP8 Scaled (High Fidelity)".to_string(),
            size_gb: 19.52,
            min_vram_gb: 24.0,
            is_compatible: specs.gpu_vram_gb >= 24.0,
            is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_fp8_scaled.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_fp8_scaled.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("quality_balanced".to_string()),
        },
        ModelQuant {
            quant_id: "fl2va_pruned_int8_convrot".to_string(),
            filename: "minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot (T2VA / FL2VA)".to_string(),
            size_gb: 19.53,
            min_vram_gb: 24.0,
            is_compatible: specs.gpu_vram_gb >= 24.0,
            is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: None,
        },
        ModelQuant {
            quant_id: "ref2va_pruned_int8_convrot".to_string(),
            filename: "minimax_h3_ref2va_pruned_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot (Ref2VA Multi-Reference)".to_string(),
            size_gb: 19.53,
            min_vram_gb: 24.0,
            is_compatible: specs.gpu_vram_gb >= 24.0,
            is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_ref2va_pruned_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "minimax_h3_ref2va_pruned_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("reference".to_string()),
        },
        ModelQuant {
            quant_id: "fl2va_int8_convrot".to_string(),
            filename: "minimax_h3_fl2va_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot Unpruned (Studio Quality)".to_string(),
            size_gb: 31.70,
            min_vram_gb: 36.0,
            is_compatible: specs.gpu_vram_gb >= 36.0,
            is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_fl2va_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "minimax_h3_fl2va_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("quality".to_string()),
        },
        ModelQuant {
            quant_id: "fl2va_pruned_bf16".to_string(),
            filename: "minimax_h3_fl2va_pruned_bf16.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors".to_string(),
            precision: "BF16 Pruned".to_string(),
            size_gb: 37.46,
            min_vram_gb: 44.0,
            is_compatible: specs.gpu_vram_gb >= 44.0,
            is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_bf16.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_bf16.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: None,
        },
        ModelQuant {
            quant_id: "fl2va_bf16".to_string(),
            filename: "minimax_h3_fl2va_bf16.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "diffusion_models/minimax_h3_fl2va_bf16.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_bf16.safetensors".to_string(),
            precision: "Full BF16 Unpruned".to_string(),
            size_gb: 61.73,
            min_vram_gb: 72.0,
            is_compatible: specs.gpu_vram_gb >= 72.0,
            is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_fl2va_bf16.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "minimax_h3_fl2va_bf16.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: None,
        },
        ModelQuant {
            quant_id: "qwen3vl_32b_minimax_h3_int8_convrot".to_string(),
            filename: "qwen3vl_32b_minimax_h3_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot Text Encoder (Qwen3-VL 32B)".to_string(),
            size_gb: 25.28,
            min_vram_gb: 16.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("minimax-h3", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
        ModelQuant {
            quant_id: "minimax_h3_video_vae_int8_convrot".to_string(),
            filename: "minimax_h3_video_vae_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "vae/minimax_h3_video_vae_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot Video VAE".to_string(),
            size_gb: 2.62,
            min_vram_gb: 4.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_video_vae_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "minimax_h3_video_vae_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
        ModelQuant {
            quant_id: "minimax_h3_audio_vae_fp32".to_string(),
            filename: "minimax_h3_audio_vae_fp32.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "vae/minimax_h3_audio_vae_fp32.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors".to_string(),
            precision: "FP32 Audio VAE".to_string(),
            size_gb: 0.56,
            min_vram_gb: 2.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_audio_vae_fp32.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "minimax_h3_audio_vae_fp32.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
    ];

    let minimax_model = ModelDescriptor {
        id: "minimax-h3".to_string(),
        name: "MiniMax-H3 Video Diffusion".to_string(),
        modality: "Video".to_string(),
        author: "Comfy-Org / MiniMax".to_string(),
        description: "State-of-the-art cinematic video generation model. Supports first-frame to video and reference generation.".to_string(),
        quants: minimax_quants,
    };

    // FastVideo FastH3 Quants (FastVideo/FastVideo-FastH3-8-Step-V2 & ComfyUI)
    let fastvideo_quants = vec![
        ModelQuant {
            quant_id: "fasth3_8step_pruned_int8_convrot".to_string(),
            filename: "fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors".to_string(),
            huggingface_repo: "FastVideo/FastVideo-FastH3-Comfy".to_string(),
            huggingface_path: "diffusion_models/fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/FastVideo/FastVideo-FastH3-Comfy/resolve/main/diffusion_models/fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot (8-Step Distilled)".to_string(),
            size_gb: 19.53,
            min_vram_gb: 20.0,
            is_compatible: specs.gpu_vram_gb >= 20.0,
            is_downloaded: check_model_downloaded("minimax-h3-fastvideo", "fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors", &_models_dir)
                || check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3-fastvideo", "fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors", &_models_dir)
                || check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("fast_draft".to_string()),
        },
        ModelQuant {
            quant_id: "fasth3_8step_pruned_bf16".to_string(),
            filename: "fastvideo_fasth3_8step_v2_pruned_bf16.safetensors".to_string(),
            huggingface_repo: "FastVideo/FastVideo-FastH3-8-Step-V2".to_string(),
            huggingface_path: "fastvideo_fasth3_8step_v2_pruned_bf16.safetensors".to_string(),
            download_url: "https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2/resolve/main/fastvideo_fasth3_8step_v2_pruned_bf16.safetensors".to_string(),
            precision: "BF16 Pruned (8-Step High Precision)".to_string(),
            size_gb: 37.46,
            min_vram_gb: 40.0,
            is_compatible: specs.gpu_vram_gb >= 40.0,
            is_downloaded: check_model_downloaded("minimax-h3-fastvideo", "fastvideo_fasth3_8step_v2_pruned_bf16.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3-fastvideo", "fastvideo_fasth3_8step_v2_pruned_bf16.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("quality".to_string()),
        },
        ModelQuant {
            quant_id: "fasth3_4step_preview_int8".to_string(),
            filename: "minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Kijai/MiniMax-H3-experimental".to_string(),
            huggingface_path: "minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot (4-Step Rapid Preview)".to_string(),
            size_gb: 19.53,
            min_vram_gb: 18.0,
            is_compatible: specs.gpu_vram_gb >= 18.0,
            is_downloaded: check_model_downloaded("minimax-h3-fastvideo", "minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3-fastvideo", "minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("prototyping".to_string()),
        },
    ];

    let fastvideo_model = ModelDescriptor {
        id: "minimax-h3-fastvideo".to_string(),
        name: "MiniMax-H3 FastVideo (8-Step Distilled)".to_string(),
        modality: "Video".to_string(),
        author: "FastVideo / Comfy-Org".to_string(),
        description: "DMD2-distilled 8-step Video Sparse Attention (VSA) model with native synchronized stereo audio.".to_string(),
        quants: fastvideo_quants,
    };

    // Wan 2.1 Quants (Comfy-Org/Wan_2.1_ComfyUI_repackaged & Wan-AI)
    let wan_quants = vec![
        ModelQuant {
            quant_id: "wan2.1_t2v_1.3B_fp16".to_string(),
            filename: "wan2.1_t2v_1.3B_fp16.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/Wan_2.1_ComfyUI_repackaged".to_string(),
            huggingface_path: "split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors".to_string(),
            precision: "FP16 Fast Prototyping (1.3B)".to_string(),
            size_gb: 2.83,
            min_vram_gb: 8.0,
            is_compatible: specs.gpu_vram_gb >= 8.0,
            is_downloaded: check_model_downloaded("wan-2.1", "wan2.1_t2v_1.3B_fp16.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("wan-2.1", "wan2.1_t2v_1.3B_fp16.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("prototyping".to_string()),
        },
        ModelQuant {
            quant_id: "wan2.1_t2v_14B_fp8_e4m3fn".to_string(),
            filename: "wan2.1_t2v_14B_fp8_e4m3fn.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/Wan_2.1_ComfyUI_repackaged".to_string(),
            huggingface_path: "split_files/diffusion_models/wan2.1_t2v_14B_fp8_e4m3fn.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/diffusion_models/wan2.1_t2v_14B_fp8_e4m3fn.safetensors".to_string(),
            precision: "FP8 Scaled Studio Quality (14B)".to_string(),
            size_gb: 14.50,
            min_vram_gb: 24.0,
            is_compatible: specs.gpu_vram_gb >= 24.0,
            is_downloaded: check_model_downloaded("wan-2.1", "wan2.1_t2v_14B_fp8_e4m3fn.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("wan-2.1", "wan2.1_t2v_14B_fp8_e4m3fn.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("quality".to_string()),
        },
        ModelQuant {
            quant_id: "wan2.1_t2v_14B_fp16".to_string(),
            filename: "wan2.1_t2v_14B_fp16.safetensors".to_string(),
            huggingface_repo: "Wan-AI/Wan2.1-T2V-14B".to_string(),
            huggingface_path: "diffusion_pytorch_model.safetensors".to_string(),
            download_url: "https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/resolve/main/diffusion_pytorch_model.safetensors".to_string(),
            precision: "FP16 Full Studio (14B)".to_string(),
            size_gb: 28.00,
            min_vram_gb: 32.0,
            is_compatible: specs.gpu_vram_gb >= 32.0,
            is_downloaded: check_model_downloaded("wan-2.1", "wan2.1_t2v_14B_fp16.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("wan-2.1", "wan2.1_t2v_14B_fp16.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("extreme_quality".to_string()),
        },
        ModelQuant {
            quant_id: "wan_2.1_vae".to_string(),
            filename: "wan_2.1_vae.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/Wan_2.1_ComfyUI_repackaged".to_string(),
            huggingface_path: "split_files/vae/wan_2.1_vae.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors".to_string(),
            precision: "FP32 Causal 3D VAE".to_string(),
            size_gb: 0.25,
            min_vram_gb: 4.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("wan-2.1", "wan_2.1_vae.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("wan-2.1", "wan_2.1_vae.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
        ModelQuant {
            quant_id: "umt5_xxl_fp8".to_string(),
            filename: "umt5_xxl_fp8_e4m3fn_scaled.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/Wan_2.1_ComfyUI_repackaged".to_string(),
            huggingface_path: "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors".to_string(),
            precision: "FP8 Scaled Text Encoder".to_string(),
            size_gb: 6.73,
            min_vram_gb: 8.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("wan-2.1", "umt5_xxl_fp8_e4m3fn_scaled.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("wan-2.1", "umt5_xxl_fp8_e4m3fn_scaled.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
    ];

    let wan_model = ModelDescriptor {
        id: "wan-2.1".to_string(),
        name: "Wan 2.1 Video Diffusion".to_string(),
        modality: "Video".to_string(),
        author: "Alibaba Wan-AI / Comfy-Org".to_string(),
        description: "Bilingual open-weight video diffusion model with 3D causal VAE and flow matching.".to_string(),
        quants: wan_quants,
    };

    // LTX-Video Quants (Lightricks)
    let ltx_quants = vec![
        ModelQuant {
            quant_id: "ltx_video_2b_fast".to_string(),
            filename: "ltx-video-2b-v0.9.1.safetensors".to_string(),
            huggingface_repo: "Lightricks/LTX-Video".to_string(),
            huggingface_path: "ltx-video-2b-v0.9.1.safetensors".to_string(),
            download_url: "https://huggingface.co/Lightricks/LTX-Video/resolve/main/ltx-video-2b-v0.9.1.safetensors".to_string(),
            precision: "BF16 Rapid Motion Draft (2B)".to_string(),
            size_gb: 5.71,
            min_vram_gb: 10.0,
            is_compatible: specs.gpu_vram_gb >= 10.0,
            is_downloaded: check_model_downloaded("ltx-video", "ltx-video-2b-v0.9.1.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("ltx-video", "ltx-video-2b-v0.9.1.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("prototyping".to_string()),
        },
        ModelQuant {
            quant_id: "ltx_video_2b_cinema".to_string(),
            filename: "ltx-video-2b-v0.9.1.safetensors".to_string(),
            huggingface_repo: "Lightricks/LTX-Video".to_string(),
            huggingface_path: "ltx-video-2b-v0.9.1.safetensors".to_string(),
            download_url: "https://huggingface.co/Lightricks/LTX-Video/resolve/main/ltx-video-2b-v0.9.1.safetensors".to_string(),
            precision: "BF16 Cinema STG-A + FP32 VAE (2B)".to_string(),
            size_gb: 5.71,
            min_vram_gb: 16.0,
            is_compatible: specs.gpu_vram_gb >= 16.0,
            is_downloaded: check_model_downloaded("ltx-video", "ltx-video-2b-v0.9.1.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("ltx-video", "ltx-video-2b-v0.9.1.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("quality".to_string()),
        },
    ];

    let ltx_model = ModelDescriptor {
        id: "ltx-video".to_string(),
        name: "LTX-Video 2B Diffusion".to_string(),
        modality: "Video".to_string(),
        author: "Lightricks".to_string(),
        description: "Real-time capable 2B spatio-temporal video model with STG-A guidance.".to_string(),
        quants: ltx_quants,
    };

    // Flux.1 Schnell Companion (Image)
    let flux_quants = vec![
        ModelQuant {
            quant_id: "flux1_schnell_fp8".to_string(),
            filename: "flux1-schnell-fp8.safetensors".to_string(),
            huggingface_repo: "black-forest-labs/FLUX.1-schnell".to_string(),
            huggingface_path: "flux1-schnell-fp8.safetensors".to_string(),
            download_url: "https://huggingface.co/black-forest-labs/FLUX.1-schnell/resolve/main/flux1-schnell-fp8.safetensors".to_string(),
            precision: "FP8 Scaled".to_string(),
            size_gb: 11.90,
            min_vram_gb: 16.0,
            is_compatible: specs.gpu_vram_gb >= 16.0,
            is_downloaded: false,
            download_progress: None,
            recommended_for: Some("parallelism".to_string()),
        },
        ModelQuant {
            quant_id: "flux1_schnell_bf16".to_string(),
            filename: "flux1-schnell.safetensors".to_string(),
            huggingface_repo: "black-forest-labs/FLUX.1-schnell".to_string(),
            huggingface_path: "flux1-schnell.safetensors".to_string(),
            download_url: "https://huggingface.co/black-forest-labs/FLUX.1-schnell/resolve/main/flux1-schnell.safetensors".to_string(),
            precision: "BF16 Full".to_string(),
            size_gb: 23.80,
            min_vram_gb: 28.0,
            is_compatible: specs.gpu_vram_gb >= 28.0,
            is_downloaded: false,
            download_progress: None,
            recommended_for: Some("quality".to_string()),
        },
    ];

    let flux_model = ModelDescriptor {
        id: "flux-1-schnell".to_string(),
        name: "FLUX.1 Schnell (Image)".to_string(),
        modality: "Image".to_string(),
        author: "Black Forest Labs".to_string(),
        description: "Ultra-fast 4-step distilled image diffusion model for instant storyboard generation.".to_string(),
        quants: flux_quants,
    };

    // Whisper Audio Companion (Audio)
    let whisper_quants = vec![
        ModelQuant {
            quant_id: "whisper_large_v3_turbo".to_string(),
            filename: "whisper-large-v3-turbo.safetensors".to_string(),
            huggingface_repo: "openai/whisper-large-v3-turbo".to_string(),
            huggingface_path: "model.safetensors".to_string(),
            download_url: "https://huggingface.co/openai/whisper-large-v3-turbo/resolve/main/model.safetensors".to_string(),
            precision: "FP16 Turbo".to_string(),
            size_gb: 1.62,
            min_vram_gb: 4.0,
            is_compatible: specs.gpu_vram_gb >= 4.0,
            is_downloaded: false,
            download_progress: None,
            recommended_for: Some("parallelism".to_string()),
        },
    ];

    let whisper_model = ModelDescriptor {
        id: "whisper-large-v3".to_string(),
        name: "Whisper Large v3 Turbo (Audio)".to_string(),
        modality: "Audio".to_string(),
        author: "OpenAI".to_string(),
        description: "High accuracy audio transcription, sound effect labeling, and subtitle synchronization.".to_string(),
        quants: whisper_quants,
    };

    // Ming 3.0 TTS 0.5B (inclusionAI/Ming-3.0-tts-0.5B + spaces/neilrao42/rti-models) - Pure Audio TTS
    let ming_quants = vec![
        ModelQuant {
            quant_id: "ming_3_0_tts_0_5b_bf16".to_string(),
            filename: "model.safetensors".to_string(),
            huggingface_repo: "inclusionAI/Ming-3.0-tts-0.5B".to_string(),
            huggingface_path: "model.safetensors".to_string(),
            download_url: "https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B/resolve/main/model.safetensors".to_string(),
            precision: "BF16 (44.1 kHz Speech)".to_string(),
            size_gb: 2.96,
            min_vram_gb: 4.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("ming-3.0-tts-0.5b", "model.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("ming-3.0-tts-0.5b", "model.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("tts".to_string()),
        },
        ModelQuant {
            quant_id: "ming_3_0_tts_campplus_safetensors".to_string(),
            filename: "campplus.safetensors".to_string(),
            huggingface_repo: "spaces/neilrao42/rti-models".to_string(),
            huggingface_path: "ming-3.0-tts-0.5b/campplus.safetensors".to_string(),
            download_url: "https://huggingface.co/spaces/neilrao42/rti-models/resolve/main/ming-3.0-tts-0.5b/campplus.safetensors".to_string(),
            precision: "FP32 CAM++ Speaker Embedding (Converted SafeTensors)".to_string(),
            size_gb: 0.03,
            min_vram_gb: 1.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("ming-3.0-tts-0.5b", "campplus.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("ming-3.0-tts-0.5b", "campplus.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
    ];

    let ming_tts_model = ModelDescriptor {
        id: "ming-3.0-tts-0.5b".to_string(),
        name: "Ming 3.0 TTS 0.5B (Audio)".to_string(),
        modality: "Audio".to_string(),
        author: "inclusionAI / HuggingFace".to_string(),
        description: "Zero-shot multilingual TTS with paralinguistic tag control ([laughter], [sigh], [breath]), reference voice cloning (campplus.safetensors + AudioVAE), and natural-language voice design.".to_string(),
        quants: ming_quants,
    };

    // Llama 3.1 Text Companion (Text)
    let llama_quants = vec![
        ModelQuant {
            quant_id: "llama_3_1_8b_q4".to_string(),
            filename: "llama-3.1-8b-instruct-model.safetensors".to_string(),
            huggingface_repo: "meta-llama/Meta-Llama-3.1-8B-Instruct".to_string(),
            huggingface_path: "model.safetensors".to_string(),
            download_url: "https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct/resolve/main/model.safetensors".to_string(),
            precision: "Q4_K_M".to_string(),
            size_gb: 4.92,
            min_vram_gb: 8.0,
            is_compatible: specs.gpu_vram_gb >= 8.0,
            is_downloaded: false,
            download_progress: None,
            recommended_for: Some("parallelism".to_string()),
        },
    ];

    let llama_model = ModelDescriptor {
        id: "llama-3-1-8b".to_string(),
        name: "Llama 3.1 8B Instruct (Text)".to_string(),
        modality: "Text".to_string(),
        author: "Meta AI".to_string(),
        description: "Scene dialogue expansion, script structuring, and cinematic prompt conditioning.".to_string(),
        quants: llama_quants,
    };

    // Simulated Peer Runners from control plane pool to demonstrate Divide and Conquer coordination
    let peer_runners = vec![
        PeerRunnerRole {
            runner_id: "runner-node-beta-2".to_string(),
            runner_name: "Render Studio Node B".to_string(),
            gpu_name: "NVIDIA GeForce RTX 4090".to_string(),
            vram_gb: 24.0,
            assigned_modalities: vec!["Image".to_string(), "Audio".to_string()],
            active_models: vec!["FLUX.1 Schnell (Image)".to_string(), "Whisper Large v3 (Audio)".to_string()],
        },
    ];

    let pool_summary = format!(
        "The RTI cloud assigns model categories to runners in your pool (configurable in the web dashboard). Each runner maintains a local job queue, executes warm jobs first, and groups tasks to minimize model swaps. With enough combined compute across your runners, models remain hot in VRAM indefinitely with zero unloading required.",
    );

    ModelCatalogResponse {
        specs: specs.clone(),
        models: vec![minimax_model, fastvideo_model, wan_model, ltx_model, flux_model, whisper_model, ming_tts_model, llama_model],
        peer_runners,
        pool_summary,
    }
}

pub fn get_auto_mode_recommendation(specs: &SystemSpecs, strategy: &str) -> AutoRecommendation {
    if strategy == "quality" {
        // Prioritize Quality: Highest precision quant that fits inside the runner's VRAM
        let (selected_quant, size) = if specs.gpu_vram_gb >= 64.0 {
            ("fl2va_bf16", 61.73)
        } else if specs.gpu_vram_gb >= 40.0 {
            ("fl2va_pruned_bf16", 37.46)
        } else if specs.gpu_vram_gb >= 32.0 {
            ("fl2va_int8_convrot", 31.70)
        } else if specs.gpu_vram_gb >= 24.0 {
            ("fl2va_pruned_fp8_scaled", 19.52)
        } else {
            ("fl2va_pruned_w6a8", 14.88)
        };

        let selected = vec![
            SelectedModelPlan {
                model_id: "minimax-h3".to_string(),
                model_name: "MiniMax-H3 Video Diffusion".to_string(),
                modality: "Video".to_string(),
                quant_id: selected_quant.to_string(),
                filename: format!("minimax_h3_{}.safetensors", selected_quant),
                precision: if size > 30.0 { "Studio Quality INT8/BF16".to_string() } else { "FP8/W6A8".to_string() },
                size_gb: size,
                download_url: format!("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_{}.safetensors", selected_quant),
            }
        ];

        AutoRecommendation {
            strategy: "quality".to_string(),
            title: "Prioritize Quality Mode".to_string(),
            description: "Loads the highest precision model weights your GPU can hold. Delivers maximum visual parameter fidelity. When switching to other tasks, models will be unloaded and reloaded from disk.".to_string(),
            selected_models: selected,
            total_vram_required_gb: size,
            fits_in_vram: specs.gpu_vram_gb >= size,
        }
    } else {
        // Prioritize Parallelism: Compact weights allowing Video + Audio + Text to coexist simultaneously
        let video_quant = if specs.gpu_vram_gb >= 24.0 {
            ("fl2va_pruned_fp8_scaled", 19.52)
        } else {
            ("fl2va_pruned_w6a8", 14.88)
        };

        let total_size = video_quant.1 + 1.62 + 4.92; // MiniMax + Whisper + Llama 3.1 = ~26GB on 32GB RTX 5090

        let selected = vec![
            SelectedModelPlan {
                model_id: "minimax-h3".to_string(),
                model_name: "MiniMax-H3 Video".to_string(),
                modality: "Video".to_string(),
                quant_id: video_quant.0.to_string(),
                filename: format!("minimax_h3_{}.safetensors", video_quant.0),
                precision: "FP8 / W6A8 Compact".to_string(),
                size_gb: video_quant.1,
                download_url: format!("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_{}.safetensors", video_quant.0),
            },
            SelectedModelPlan {
                model_id: "whisper-large-v3".to_string(),
                model_name: "Whisper Large v3 Turbo".to_string(),
                modality: "Audio".to_string(),
                quant_id: "whisper_large_v3_turbo".to_string(),
                filename: "whisper-large-v3-turbo.safetensors".to_string(),
                precision: "FP16 Turbo".to_string(),
                size_gb: 1.62,
                download_url: "https://huggingface.co/openai/whisper-large-v3-turbo/resolve/main/model.safetensors".to_string(),
            },
            SelectedModelPlan {
                model_id: "llama-3-1-8b".to_string(),
                model_name: "Llama 3.1 8B Instruct".to_string(),
                modality: "Text".to_string(),
                quant_id: "llama_3_1_8b_q4".to_string(),
                filename: "llama-3.1-8b-instruct-model.safetensors".to_string(),
                precision: "Q4_K_M".to_string(),
                size_gb: 4.92,
                download_url: "https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct/resolve/main/model.safetensors".to_string(),
            },
        ];

        AutoRecommendation {
            strategy: "parallelism".to_string(),
            title: "Prioritize Parallelism Mode".to_string(),
            description: "Fits multiple models (Video + Audio + Text) concurrently in VRAM. Eliminates model unload/reload delays for fast multimodal pipelines.".to_string(),
            selected_models: selected,
            total_vram_required_gb: (total_size * 10.0).round() / 10.0,
            fits_in_vram: specs.gpu_vram_gb >= total_size,
        }
    }
}

/// Auto-detection download plan: determines the small/fast prototyping weights
/// AND the maximum size fittable large/quality weights that comfortably fit detected GPU VRAM.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct AutoDownloadPlan {
    pub family: String,
    pub fast_prototyping_quant: ModelQuant,
    pub studio_quality_quant: ModelQuant,
    pub companion_files: Vec<ModelQuant>,
    pub explanation: String,
}

pub fn get_auto_download_plan(family: &str, specs: &SystemSpecs, enclave_dir: &Path) -> Result<AutoDownloadPlan, String> {
    let catalog = get_model_catalog(specs, enclave_dir);
    let lower_family = family.to_ascii_lowercase();

    if lower_family.contains("wan") {
        let wan = catalog.models.iter().find(|m| m.id == "wan-2.1")
            .ok_or_else(|| "Wan 2.1 model definition not found".to_string())?;

        let proto = wan.quants.iter().find(|q| q.quant_id == "wan2.1_t2v_1.3B_fp16")
            .cloned().ok_or_else(|| "Wan 1.3B quant not found".to_string())?;

        // On RTX 5090 (32GB VRAM), select the 14B model!
        let quality = if specs.gpu_vram_gb >= 30.0 {
            wan.quants.iter().find(|q| q.quant_id == "wan2.1_t2v_14B_fp16" || q.quant_id == "wan2.1_t2v_14B_fp8_e4m3fn")
                .cloned().unwrap_or_else(|| proto.clone())
        } else if specs.gpu_vram_gb >= 20.0 {
            wan.quants.iter().find(|q| q.quant_id == "wan2.1_t2v_14B_fp8_e4m3fn")
                .cloned().unwrap_or_else(|| proto.clone())
        } else {
            proto.clone()
        };

        let companions: Vec<ModelQuant> = wan.quants.iter()
            .filter(|q| q.recommended_for.as_deref() == Some("companion"))
            .cloned().collect();

        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Paired Wan 2.1 1.3B ({:.1} GB) for rapid drafting and Wan 2.1 14B ({:.1} GB) for studio production quality.",
            specs.gpu_name, specs.gpu_vram_gb, proto.size_gb, quality.size_gb
        );

        Ok(AutoDownloadPlan {
            family: "wan-2.1".to_string(),
            fast_prototyping_quant: proto,
            studio_quality_quant: quality,
            companion_files: companions,
            explanation,
        })
    } else if lower_family.contains("minimax") {
        let mm = catalog.models.iter().find(|m| m.id == "minimax-h3")
            .ok_or_else(|| "MiniMax H3 model definition not found".to_string())?;

        let proto = mm.quants.iter().find(|q| q.quant_id == "fl2va_pruned_int8_convrot")
            .or_else(|| mm.quants.iter().find(|q| q.quant_id == "fl2va_pruned_w6a8"))
            .cloned().ok_or_else(|| "MiniMax fast draft quant not found".to_string())?;

        let quality = if specs.gpu_vram_gb >= 30.0 {
            mm.quants.iter().find(|q| q.quant_id == "fl2va_int8_convrot")
                .cloned().unwrap_or_else(|| proto.clone())
        } else {
            proto.clone()
        };

        let companions: Vec<ModelQuant> = mm.quants.iter()
            .filter(|q| q.recommended_for.as_deref() == Some("companion"))
            .cloned().collect();

        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Paired MiniMax H3 Pruned INT8 ({:.1} GB) for fast scene blocking and Unpruned INT8 ConvRot ({:.1} GB) for studio cinema takes (+ VAE & Qwen3-VL companions).",
            specs.gpu_name, specs.gpu_vram_gb, proto.size_gb, quality.size_gb
        );

        Ok(AutoDownloadPlan {
            family: "minimax-h3".to_string(),
            fast_prototyping_quant: proto,
            studio_quality_quant: quality,
            companion_files: companions,
            explanation,
        })
    } else if lower_family.contains("fastvideo") {
        let fv = catalog.models.iter().find(|m| m.id == "minimax-h3-fastvideo")
            .ok_or_else(|| "FastVideo FastH3 model definition not found".to_string())?;

        let proto = fv.quants.iter().find(|q| q.quant_id.contains("4step") || q.quant_id.contains("int8"))
            .cloned().ok_or_else(|| "FastVideo quant not found".to_string())?;

        let quality = if specs.gpu_vram_gb >= 40.0 {
            fv.quants.iter().find(|q| q.quant_id.contains("bf16"))
                .cloned().unwrap_or_else(|| proto.clone())
        } else {
            proto.clone()
        };

        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Paired FastVideo FastH3 8-Step Distilled ({:.1} GB) with Video Sparse Attention for 5x faster generation and synchronized audio.",
            specs.gpu_name, specs.gpu_vram_gb, proto.size_gb
        );

        Ok(AutoDownloadPlan {
            family: "minimax-h3-fastvideo".to_string(),
            fast_prototyping_quant: proto,
            studio_quality_quant: quality,
            companion_files: vec![],
            explanation,
        })
    } else if lower_family.contains("ming") || lower_family.contains("tts") {
        let ming = catalog.models.iter().find(|m| m.id == "ming-3.0-tts-0.5b")
            .ok_or_else(|| "Ming 3.0 TTS model definition not found".to_string())?;

        let quant = ming.quants[0].clone();
        let companions: Vec<ModelQuant> = ming
            .quants
            .iter()
            .filter(|q| q.recommended_for.as_deref() == Some("companion"))
            .cloned()
            .collect();
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Selected Ming 3.0 TTS 0.5B ({:.2} GB) + converted CAM++ speaker extractor (campplus.safetensors from spaces/neilrao42/rti-models) for zero-shot 44.1 kHz speech synthesis and reference voice cloning.",
            specs.gpu_name, specs.gpu_vram_gb, quant.size_gb
        );

        Ok(AutoDownloadPlan {
            family: "ming-3.0-tts-0.5b".to_string(),
            fast_prototyping_quant: quant.clone(),
            studio_quality_quant: quant,
            companion_files: companions,
            explanation,
        })
    } else if lower_family.contains("ltx") {
        let ltx = catalog.models.iter().find(|m| m.id == "ltx-video")
            .ok_or_else(|| "LTX-Video model definition not found".to_string())?;

        let proto = ltx.quants.iter().find(|q| q.quant_id == "ltx_video_2b_fast")
            .cloned().unwrap_or_else(|| ltx.quants[0].clone());

        let quality = ltx.quants.iter().find(|q| q.quant_id == "ltx_video_2b_cinema")
            .cloned().unwrap_or_else(|| proto.clone());

        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Paired LTX-Video 2B for rapid Euler drafts and 30-step spatial-temporal guidance (STG-A) for crisp cinema rendering.",
            specs.gpu_name, specs.gpu_vram_gb
        );

        Ok(AutoDownloadPlan {
            family: "ltx-video".to_string(),
            fast_prototyping_quant: proto,
            studio_quality_quant: quality,
            companion_files: vec![],
            explanation,
        })
    } else {
        Err(format!("Unknown model family: {}. Supported: wan-2.1, minimax-h3, ltx-video", family))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_native_hardware_detection() {
        let temp_dir = std::env::temp_dir();
        let specs = detect_hardware(&temp_dir);
        println!("[test_native_hardware_detection] GPU: {} ({:.1} GB VRAM)", specs.gpu_name, specs.gpu_vram_gb);
        println!("[test_native_hardware_detection] CPU: {} ({} cores)", specs.cpu_name, specs.cpu_cores);
        println!("[test_native_hardware_detection] RAM: {:.1} GB", specs.ram_total_gb);
        println!("[test_native_hardware_detection] Disk: {:.1} GB free / {:.1} GB total", specs.disk_free_gb, specs.disk_total_gb);

        assert!(!specs.cpu_name.is_empty());
        assert!(specs.cpu_cores > 0);
        #[cfg(target_os = "windows")]
        {
            assert!(specs.ram_total_gb > 0.0);
            assert!(specs.disk_total_gb > 0.0);
            assert!(!specs.gpu_name.is_empty());
        }
    }
}

