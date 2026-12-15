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
    #[serde(default)]
    pub is_preferred: bool,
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
    #[serde(default)]
    pub is_downloaded: bool,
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

/// Canonical storage subdirectory for model families that share base/companion weights on disk.
pub fn canonical_storage_model_id(model_id: &str) -> &str {
    match model_id {
        "minimax-h3-pi-2step-dwd" | "minimax-h3-pi-4step-dwd" => "minimax-h3",
        "ace-music-v1-flash" | "ace-music-v1-flash.safetensors" | "acemusic-flash" => "ace-music-v1-flash",
        "ace-step-1.5-turbo" | "ace-step-1.5-turbo.safetensors" | "acestep-v15-turbo" => "ace-step-1.5",
        m if m.starts_with("seedvr2") => "seedvr2",
        other => other,
    }
}

fn check_model_downloaded(model_id: &str, filename: &str, models_dir: &Path) -> bool {
    let storage_id = canonical_storage_model_id(model_id);
    if crate::model_store::ModelStore::sanitize_model_id(storage_id).is_err() {
        return false;
    }
    if models_dir.join(filename).exists() || models_dir.join(storage_id).join(filename).exists() {
        return true;
    }
    let default_dir = crate::model_store::ModelStore::default_dir();
    if default_dir.join(filename).exists() || default_dir.join(storage_id).join(filename).exists() {
        return true;
    }
    if std::path::PathBuf::from(r"c:\repos\rti\models").join(storage_id).join(filename).exists() {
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
    if std::path::PathBuf::from(r"c:\repos\rti\test_models").join(storage_id).join(filename).exists() {
        return true;
    }
    false
}

pub fn get_model_catalog(specs: &SystemSpecs, enclave_dir: &Path) -> ModelCatalogResponse {
    let _models_dir = get_models_directory(enclave_dir);

    // Lakonik pi-H3 2-Step DWD (Default / Preferred Video+Audio Engine)
    // Shares base FL2VA DiT, Qwen3-VL text encoder, and Audio/Video VAE files under models/minimax-h3/.
    let pi_h3_quants = vec![
        ModelQuant {
            quant_id: "pi_h3_2step_dwd_int8_convrot".to_string(),
            filename: "pi_h3_2step_dwd_adapter_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Lakonik/pi-H3".to_string(),
            huggingface_path: "pi_h3_2step_dwd_adapter_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_2step_dwd_adapter_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot 2-Step DWD Adapter + 8-Layer Pixel Head".to_string(),
            size_gb: 2.09,
            min_vram_gb: 24.0,
            is_compatible: specs.gpu_vram_gb >= 24.0,
            is_downloaded: check_model_downloaded("minimax-h3", "pi_h3_2step_dwd_adapter_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "pi_h3_2step_dwd_adapter_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("preferred".to_string()),
        },
        ModelQuant {
            quant_id: "fl2va_pruned_int8_convrot".to_string(),
            filename: "minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot Base DiT (Shared with MiniMax-H3)".to_string(),
            size_gb: 19.53,
            min_vram_gb: 24.0,
            is_compatible: specs.gpu_vram_gb >= 24.0,
            is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("required_base".to_string()),
        },
        ModelQuant {
            quant_id: "qwen3vl_32b_minimax_h3_int8_convrot".to_string(),
            filename: "qwen3vl_32b_minimax_h3_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot Text/Vision Encoder (Qwen3-VL 32B)".to_string(),
            size_gb: 25.28,
            min_vram_gb: 16.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("minimax-h3", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
        ModelQuant {
            quant_id: "minimax_h3_audio_vae_fp32".to_string(),
            filename: "minimax_h3_audio_vae_fp32.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "vae/minimax_h3_audio_vae_fp32.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors".to_string(),
            precision: "FP32 Stereo Audio VAE (32 kHz)".to_string(),
            size_gb: 0.56,
            min_vram_gb: 2.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_audio_vae_fp32.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "minimax_h3_audio_vae_fp32.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
        ModelQuant {
            quant_id: "minimax_h3_video_vae_int8_convrot".to_string(),
            filename: "minimax_h3_video_vae_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "vae/minimax_h3_video_vae_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot Video VAE (Optional — FL2VA Image Conditioning Only)".to_string(),
            size_gb: 2.62,
            min_vram_gb: 4.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_video_vae_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "minimax_h3_video_vae_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("optional_companion".to_string()),
        },
    ];

    let pi_h3_4step_quants = vec![
        ModelQuant {
            quant_id: "pi_h3_4step_dwd_int8_convrot".to_string(),
            filename: "pi_h3_4step_dwd_adapter_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Lakonik/pi-H3".to_string(),
            huggingface_path: "pi_h3_4step_dwd_adapter_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_4step_dwd_adapter_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot 4-Step DWD Adapter + 8-Layer Pixel Head".to_string(),
            size_gb: 2.09,
            min_vram_gb: 24.0,
            is_compatible: specs.gpu_vram_gb >= 24.0,
            is_downloaded: check_model_downloaded("minimax-h3", "pi_h3_4step_dwd_adapter_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "pi_h3_4step_dwd_adapter_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("quality".to_string()),
        },
        pi_h3_quants[1].clone(),
        pi_h3_quants[2].clone(),
        pi_h3_quants[3].clone(),
        pi_h3_quants[4].clone(),
    ];

    let pi_h3_4step_model = ModelDescriptor {
        id: "minimax-h3-pi-4step-dwd".to_string(),
        name: "Lakonik pi-H3 4-Step DWD (High Fidelity)".to_string(),
        modality: "Video".to_string(),
        author: "Lakonik / MiniMax".to_string(),
        description: "Highest-fidelity few-step video+audio engine. 4-step pi-Flow v2 + DWD adapter with an 8-layer windowed-transformer pixel head — sharper textures, stronger prompt/motion coherence, and cleaner audio than 2-step while skipping the 36-layer Video VAE. Shares base and companion weights with MiniMax-H3 on disk.".to_string(),
        is_preferred: true,
        quants: pi_h3_4step_quants,
    };

    let pi_h3_model = ModelDescriptor {
        id: "minimax-h3-pi-2step-dwd".to_string(),
        name: "Lakonik pi-H3 2-Step DWD".to_string(),
        modality: "Video".to_string(),
        author: "Lakonik / MiniMax".to_string(),
        description: "Fast draft/previs video+audio engine. 2-step pi-Flow v2 + DWD adapter with an 8-layer pixel decoder head — 10x faster than vanilla 20-step MiniMax-H3 and skips Video VAE decoding on T2VA. Shares base and companion weights with vanilla MiniMax-H3 on disk.".to_string(),
        is_preferred: true,
        quants: pi_h3_quants,
    };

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
        name: "MiniMax-H3 Video Diffusion (Vanilla 20-Step)".to_string(),
        modality: "Video".to_string(),
        author: "Comfy-Org / MiniMax".to_string(),
        description: "Full vanilla 20-step MiniMax-H3 FL2VA & Ref2VA video+audio diffusion model. Shares companion weights with Lakonik pi-H3 on disk.".to_string(),
        is_preferred: false,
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
                || check_model_downloaded("minimax-h3", "fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3-fastvideo", "fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors", &_models_dir)
                || check_model_downloaded("minimax-h3", "fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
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
        ModelQuant {
            quant_id: "qwen3vl_32b_minimax_h3_int8_convrot".to_string(),
            filename: "qwen3vl_32b_minimax_h3_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot Text Encoder (Shared Qwen3-VL 32B)".to_string(),
            size_gb: 25.28,
            min_vram_gb: 16.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("minimax-h3", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", &_models_dir)
                || check_model_downloaded("minimax-h3-fastvideo", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", &_models_dir)
                || check_model_downloaded("minimax-h3-fastvideo", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
        ModelQuant {
            quant_id: "minimax_h3_video_vae_int8_convrot".to_string(),
            filename: "minimax_h3_video_vae_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "vae/minimax_h3_video_vae_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot Video VAE (Shared)".to_string(),
            size_gb: 2.62,
            min_vram_gb: 4.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_video_vae_int8_convrot.safetensors", &_models_dir)
                || check_model_downloaded("minimax-h3-fastvideo", "minimax_h3_video_vae_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "minimax_h3_video_vae_int8_convrot.safetensors", &_models_dir)
                || check_model_downloaded("minimax-h3-fastvideo", "minimax_h3_video_vae_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
        ModelQuant {
            quant_id: "minimax_h3_audio_vae_fp32".to_string(),
            filename: "minimax_h3_audio_vae_fp32.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/MiniMax-H3".to_string(),
            huggingface_path: "vae/minimax_h3_audio_vae_fp32.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors".to_string(),
            precision: "FP32 Audio VAE (Shared)".to_string(),
            size_gb: 0.56,
            min_vram_gb: 2.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_audio_vae_fp32.safetensors", &_models_dir)
                || check_model_downloaded("minimax-h3-fastvideo", "minimax_h3_audio_vae_fp32.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("minimax-h3", "minimax_h3_audio_vae_fp32.safetensors", &_models_dir)
                || check_model_downloaded("minimax-h3-fastvideo", "minimax_h3_audio_vae_fp32.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
    ];

    let fastvideo_model = ModelDescriptor {
        id: "minimax-h3-fastvideo".to_string(),
        name: "MiniMax-H3 FastVideo (FastH3 8-Step)".to_string(),
        modality: "Video".to_string(),
        author: "FastVideo / Comfy-Org".to_string(),
        description: "DMD2-distilled 8-step Video Sparse Attention (VSA) FastH3 model with native synchronized stereo audio. Shares Qwen3-VL and VAE companions with MiniMax-H3.".to_string(),
        is_preferred: false,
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
        is_preferred: false,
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
        is_preferred: false,
        quants: ltx_quants,
    };

    // SenseNova-U1.6-8B-MoT (sensenova/SenseNova-U1.6-8B-MoT-Native + LoRAs) - Pure-Rust Candle Image Gen & Editing
    let sensenova_quants = vec![
        ModelQuant {
            quant_id: "sensenova_u16_int8_convrot".to_string(),
            filename: "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors".to_string(),
            huggingface_repo: "sensenova/SenseNova-U1.6-8B-MoT-Native".to_string(),
            huggingface_path: "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors".to_string(),
            download_url: "https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-Native/resolve/main/SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors".to_string(),
            precision: "INT8 ConvRot W8A8 (Recommended 18 GB Unified MoT)".to_string(),
            size_gb: 18.87,
            min_vram_gb: 20.0,
            is_compatible: specs.gpu_vram_gb >= 20.0 || specs.ram_total_gb >= 32.0,
            is_downloaded: check_model_downloaded("sensenova-u1.6-8b-mot", "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("sensenova-u1.6-8b-mot", "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("image".to_string()),
        },
        ModelQuant {
            quant_id: "sensenova_u16_fp8_e4m3fn".to_string(),
            filename: "SenseNova-U1.6-FP8-E4M3FN-W8A8.safetensors".to_string(),
            huggingface_repo: "sensenova/SenseNova-U1.6-8B-MoT-Native".to_string(),
            huggingface_path: "SenseNova-U1.6-FP8-E4M3FN-W8A8.safetensors".to_string(),
            download_url: "https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-Native/resolve/main/SenseNova-U1.6-FP8-E4M3FN-W8A8.safetensors".to_string(),
            precision: "FP8 E4M3FN W8A8 (18.9 GB Unified MoT)".to_string(),
            size_gb: 18.87,
            min_vram_gb: 20.0,
            is_compatible: specs.gpu_vram_gb >= 20.0 || specs.ram_total_gb >= 32.0,
            is_downloaded: check_model_downloaded("sensenova-u1.6-8b-mot", "SenseNova-U1.6-FP8-E4M3FN-W8A8.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("sensenova-u1.6-8b-mot", "SenseNova-U1.6-FP8-E4M3FN-W8A8.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: None,
        },
        ModelQuant {
            quant_id: "sensenova_u16_bf16".to_string(),
            filename: "SenseNova-U1.6-BF16.safetensors".to_string(),
            huggingface_repo: "sensenova/SenseNova-U1.6-8B-MoT-Native".to_string(),
            huggingface_path: "SenseNova-U1.6-BF16.safetensors".to_string(),
            download_url: "https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-Native/resolve/main/SenseNova-U1.6-BF16.safetensors".to_string(),
            precision: "BF16 Consolidated Full Precision (35.1 GB)".to_string(),
            size_gb: 35.07,
            min_vram_gb: 40.0,
            is_compatible: specs.gpu_vram_gb >= 40.0,
            is_downloaded: check_model_downloaded("sensenova-u1.6-8b-mot", "SenseNova-U1.6-BF16.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("sensenova-u1.6-8b-mot", "SenseNova-U1.6-BF16.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("quality".to_string()),
        },
        ModelQuant {
            quant_id: "sensenova_u16_lora_4step".to_string(),
            filename: "SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors".to_string(),
            huggingface_repo: "sensenova/SenseNova-U1.6-8B-MoT-LoRAs".to_string(),
            huggingface_path: "SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors".to_string(),
            download_url: "https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-LoRAs/resolve/main/SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors".to_string(),
            precision: "BF16 4-Step Distilled Turbo LoRA (CFG=1.0, 12.5x faster)".to_string(),
            size_gb: 1.76,
            min_vram_gb: 2.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("sensenova-u1.6-8b-mot", "SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("sensenova-u1.6-8b-mot", "SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
        ModelQuant {
            quant_id: "sensenova_u16_lora_8step".to_string(),
            filename: "SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors".to_string(),
            huggingface_repo: "sensenova/SenseNova-U1.6-8B-MoT-LoRAs".to_string(),
            huggingface_path: "SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors".to_string(),
            download_url: "https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-LoRAs/resolve/main/SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors".to_string(),
            precision: "BF16 8-Step Distilled High-Detail LoRA (CFG=1.0)".to_string(),
            size_gb: 1.76,
            min_vram_gb: 2.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("sensenova-u1.6-8b-mot", "SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("sensenova-u1.6-8b-mot", "SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
    ];

    let sensenova_model = ModelDescriptor {
        id: "sensenova-u1.6-8b-mot".to_string(),
        name: "SenseNova-U1.6 8B MoT (Image Gen & Editing)".to_string(),
        modality: "Image".to_string(),
        author: "SenseTime SenseNova (Apache 2.0)".to_string(),
        description: "Pure-Rust Candle VAE-free unified Mixture-of-Transformers (NEO-unify) for native text-to-image (up to 4K) and single/multi-reference image editing with 4-step/8-step distilled LoRAs. Zero Python, strictly .safetensors-only.".to_string(),
        is_preferred: false,
        quants: sensenova_quants,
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
        is_preferred: false,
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
        name: "Whisper Large v3 Turbo".to_string(),
        modality: "Audio & Music".to_string(),
        author: "OpenAI".to_string(),
        description: "High accuracy audio transcription, sound effect labeling, and subtitle synchronization.".to_string(),
        is_preferred: false,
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
            recommended_for: Some("preferred".to_string()),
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
        name: "Ming 3.0 TTS 0.5B".to_string(),
        modality: "Text-to-Speech".to_string(),
        author: "inclusionAI / HuggingFace".to_string(),
        description: "Zero-shot multilingual TTS with paralinguistic tag control ([laughter], [sigh], [breath]), reference voice cloning (campplus.safetensors + AudioVAE), and natural-language voice design.".to_string(),
        is_preferred: true,
        quants: ming_quants,
    };

    // ACE-Step 1.5 Turbo (ACE-Step/Ace-Step1.5) - Pure-Rust Candle 48 kHz Stereo Music Generator
    let acestep_quants = vec![
        ModelQuant {
            quant_id: "acestep_v15_turbo_bf16".to_string(),
            filename: "acestep_v15_turbo.safetensors".to_string(),
            huggingface_repo: "ACE-Step/Ace-Step1.5".to_string(),
            huggingface_path: "acestep-v15-turbo/model.safetensors".to_string(),
            download_url: "https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/main/acestep-v15-turbo/model.safetensors".to_string(),
            precision: "BF16 8-Step Turbo DiT (48 kHz Stereo Music)".to_string(),
            size_gb: 4.79,
            min_vram_gb: 8.0,
            is_compatible: specs.gpu_vram_gb >= 8.0 || specs.ram_total_gb >= 16.0,
            is_downloaded: check_model_downloaded("ace-step-1.5", "acestep_v15_turbo.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("ace-step-1.5", "acestep_v15_turbo.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("music".to_string()),
        },
        ModelQuant {
            quant_id: "acestep_qwen3_embedding_0_6b".to_string(),
            filename: "acestep_qwen3_embedding_0.6b.safetensors".to_string(),
            huggingface_repo: "ACE-Step/Ace-Step1.5".to_string(),
            huggingface_path: "Qwen3-Embedding-0.6B/model.safetensors".to_string(),
            download_url: "https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/main/Qwen3-Embedding-0.6B/model.safetensors".to_string(),
            precision: "BF16 Qwen3-Embedding-0.6B Text & Lyric Encoder".to_string(),
            size_gb: 1.19,
            min_vram_gb: 2.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("ace-step-1.5", "acestep_qwen3_embedding_0.6b.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("ace-step-1.5", "acestep_qwen3_embedding_0.6b.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
        ModelQuant {
            quant_id: "acestep_oobleck_vae".to_string(),
            filename: "acestep_oobleck_vae.safetensors".to_string(),
            huggingface_repo: "ACE-Step/Ace-Step1.5".to_string(),
            huggingface_path: "vae/diffusion_pytorch_model.safetensors".to_string(),
            download_url: "https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/main/vae/diffusion_pytorch_model.safetensors".to_string(),
            precision: "FP32/BF16 AutoencoderOobleck 48 kHz Stereo Audio VAE".to_string(),
            size_gb: 0.34,
            min_vram_gb: 2.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("ace-step-1.5", "acestep_oobleck_vae.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("ace-step-1.5", "acestep_oobleck_vae.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
    ];

    // ACE Music V1 Flash (Default 48 kHz Stereo Music Generator — ACE-Music/ACE-Music-V1-Flash, strictly .safetensors-only)
    let acemusic_flash_quants = vec![
        ModelQuant {
            quant_id: "acemusic_v1_flash_bf16".to_string(),
            filename: "dit/weights.safetensors".to_string(),
            huggingface_repo: "ACE-Music/ACE-Music-V1-Flash".to_string(),
            huggingface_path: "dit/weights.safetensors".to_string(),
            download_url: "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/resolve/main/dit/weights.safetensors".to_string(),
            precision: "BF16 Bidirectional FlowText2Music DiT + Dual Qwen3.5-0.6B Encoders".to_string(),
            size_gb: 5.88,
            min_vram_gb: 12.0,
            is_compatible: specs.gpu_vram_gb >= 12.0 || specs.ram_total_gb >= 16.0,
            is_downloaded: check_model_downloaded("ace-music-v1-flash", "dit/weights.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("ace-music-v1-flash", "dit/weights.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("preferred".to_string()),
        },
        ModelQuant {
            quant_id: "acemusic_v1_flash_lm_bf16".to_string(),
            filename: "lm/model.safetensors".to_string(),
            huggingface_repo: "ACE-Music/ACE-Music-V1-Flash".to_string(),
            huggingface_path: "lm/model.safetensors".to_string(),
            download_url: "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/resolve/main/lm/model.safetensors".to_string(),
            precision: "BF16 Looped Qwen3.5-2B Music Token LM".to_string(),
            size_gb: 3.90,
            min_vram_gb: 12.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("ace-music-v1-flash", "lm/model.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("ace-music-v1-flash", "lm/model.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
        ModelQuant {
            quant_id: "acemusic_v1_flash_decoder_f32".to_string(),
            filename: "decoder/weights.safetensors".to_string(),
            huggingface_repo: "ACE-Music/ACE-Music-V1-Flash".to_string(),
            huggingface_path: "decoder/weights.safetensors".to_string(),
            download_url: "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/resolve/main/decoder/weights.safetensors".to_string(),
            precision: "F32 EAR_VAE2 SpecDecoder + 4096-pt iSTFT (48 kHz Stereo)".to_string(),
            size_gb: 0.72,
            min_vram_gb: 8.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("ace-music-v1-flash", "decoder/weights.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("ace-music-v1-flash", "decoder/weights.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
    ];

    let acemusic_flash_model = ModelDescriptor {
        id: "ace-music-v1-flash".to_string(),
        name: "ACE Music V1 Flash".to_string(),
        modality: "Audio & Music".to_string(),
        author: "ACE Music (acemusic.ai)".to_string(),
        description: "Pure-Rust Candle Looped Qwen3.5-2B LM + Bidirectional FlowText2Music DiT (16-NFE AB3) + EAR_VAE2 SpecDecoder (48 kHz stereo, streaming up to 10 min). Strictly .safetensors-only.".to_string(),
        is_preferred: true,
        quants: acemusic_flash_quants,
    };

    let acestep_model = ModelDescriptor {
        id: "ace-step-1.5".to_string(),
        name: "ACE-Step 1.5 Turbo Music".to_string(),
        modality: "Audio & Music".to_string(),
        author: "ACE-Step".to_string(),
        description: "Pure-Rust Candle 8-step turbo music & cinematic soundtrack generator (10s-600s, 48 kHz stereo) with caption, BPM, key/scale, time signature, instrumental/vocal lyrics, and reference timbre conditioning. Strictly .safetensors-only.".to_string(),
        is_preferred: false,
        quants: acestep_quants,
    };

    // SeedVR2 One-Step Video & Image Restoration / Super-Resolution (Comfy-Org/SeedVR2, strictly .safetensors-only)
    let seedvr2_quants = vec![
        ModelQuant {
            quant_id: "seedvr2_3b_int8_convrot".to_string(),
            filename: "seedvr2_3b_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/SeedVR2".to_string(),
            huggingface_path: "diffusion_models/seedvr2_3b_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot 3B NaDiT (Fast 1-Step Video/Image Upscaler)".to_string(),
            size_gb: 3.46,
            min_vram_gb: 8.0,
            is_compatible: specs.gpu_vram_gb >= 8.0 || specs.ram_total_gb >= 16.0,
            is_downloaded: check_model_downloaded("seedvr2", "seedvr2_3b_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("seedvr2", "seedvr2_3b_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("upscale".to_string()),
        },
        ModelQuant {
            quant_id: "seedvr2_3b_fp8_e4m3fn".to_string(),
            filename: "seedvr2_3b_fp8_e4m3fn.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/SeedVR2".to_string(),
            huggingface_path: "diffusion_models/seedvr2_3b_fp8_e4m3fn.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_fp8_e4m3fn.safetensors".to_string(),
            precision: "FP8 E4M3FN 3B NaDiT".to_string(),
            size_gb: 3.39,
            min_vram_gb: 8.0,
            is_compatible: specs.gpu_vram_gb >= 8.0 || specs.ram_total_gb >= 16.0,
            is_downloaded: check_model_downloaded("seedvr2", "seedvr2_3b_fp8_e4m3fn.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("seedvr2", "seedvr2_3b_fp8_e4m3fn.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: None,
        },
        ModelQuant {
            quant_id: "seedvr2_3b_fp16".to_string(),
            filename: "seedvr2_3b_fp16.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/SeedVR2".to_string(),
            huggingface_path: "diffusion_models/seedvr2_3b_fp16.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_fp16.safetensors".to_string(),
            precision: "FP16 3B NaDiT".to_string(),
            size_gb: 6.78,
            min_vram_gb: 12.0,
            is_compatible: specs.gpu_vram_gb >= 12.0 || specs.ram_total_gb >= 24.0,
            is_downloaded: check_model_downloaded("seedvr2", "seedvr2_3b_fp16.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("seedvr2", "seedvr2_3b_fp16.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: None,
        },
        ModelQuant {
            quant_id: "seedvr2_7b_int8_convrot".to_string(),
            filename: "seedvr2_7b_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/SeedVR2".to_string(),
            huggingface_path: "diffusion_models/seedvr2_7b_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_7b_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot 7B NaDiT (Studio Video/Image Upscaler)".to_string(),
            size_gb: 8.33,
            min_vram_gb: 16.0,
            is_compatible: specs.gpu_vram_gb >= 16.0 || specs.ram_total_gb >= 32.0,
            is_downloaded: check_model_downloaded("seedvr2", "seedvr2_7b_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("seedvr2", "seedvr2_7b_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("quality".to_string()),
        },
        ModelQuant {
            quant_id: "seedvr2_7b_sharp_int8_convrot".to_string(),
            filename: "seedvr2_7b_sharp_int8_convrot.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/SeedVR2".to_string(),
            huggingface_path: "diffusion_models/seedvr2_7b_sharp_int8_convrot.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_7b_sharp_int8_convrot.safetensors".to_string(),
            precision: "INT8 ConvRot 7B Sharp NaDiT (Crisp Detail Restoration)".to_string(),
            size_gb: 8.33,
            min_vram_gb: 16.0,
            is_compatible: specs.gpu_vram_gb >= 16.0 || specs.ram_total_gb >= 32.0,
            is_downloaded: check_model_downloaded("seedvr2", "seedvr2_7b_sharp_int8_convrot.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("seedvr2", "seedvr2_7b_sharp_int8_convrot.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: None,
        },
        ModelQuant {
            quant_id: "seedvr2_7b_fp16".to_string(),
            filename: "seedvr2_7b_fp16.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/SeedVR2".to_string(),
            huggingface_path: "diffusion_models/seedvr2_7b_fp16.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_7b_fp16.safetensors".to_string(),
            precision: "FP16 7B NaDiT".to_string(),
            size_gb: 16.48,
            min_vram_gb: 24.0,
            is_compatible: specs.gpu_vram_gb >= 24.0,
            is_downloaded: check_model_downloaded("seedvr2", "seedvr2_7b_fp16.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("seedvr2", "seedvr2_7b_fp16.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: None,
        },
        ModelQuant {
            quant_id: "seedvr2_ema_vae_fp16".to_string(),
            filename: "seedvr2_ema_vae_fp16.safetensors".to_string(),
            huggingface_repo: "Comfy-Org/SeedVR2".to_string(),
            huggingface_path: "vae/seedvr2_ema_vae_fp16.safetensors".to_string(),
            download_url: "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors".to_string(),
            precision: "FP16 3D Causal EMA Video VAE (Required Companion)".to_string(),
            size_gb: 0.50,
            min_vram_gb: 2.0,
            is_compatible: true,
            is_downloaded: check_model_downloaded("seedvr2", "seedvr2_ema_vae_fp16.safetensors", &_models_dir),
            download_progress: if check_model_downloaded("seedvr2", "seedvr2_ema_vae_fp16.safetensors", &_models_dir) { Some(1.0) } else { None },
            recommended_for: Some("companion".to_string()),
        },
    ];

    let seedvr2_model = ModelDescriptor {
        id: "seedvr2".to_string(),
        name: "SeedVR2 Video & Image Super-Resolution (Video)".to_string(),
        modality: "Video".to_string(),
        author: "ByteDance-Seed / Comfy-Org".to_string(),
        description: "Pure-Rust Candle 1-step diffusion video & image super-resolution and restoration (3B & 7B/7B-sharp NaDiT + 3D Causal EMA VAE + Wavelet/AdaIN color fix). Zero Python, strictly .safetensors-only.".to_string(),
        is_preferred: false,
        quants: seedvr2_quants,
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
        is_preferred: false,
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
        models: vec![pi_h3_model, pi_h3_4step_model, acemusic_flash_model, ming_tts_model, seedvr2_model, sensenova_model, acestep_model, minimax_model, fastvideo_model, wan_model, ltx_model, flux_model, whisper_model, llama_model],
        peer_runners,
        pool_summary,
    }
}

pub fn get_auto_mode_recommendation(specs: &SystemSpecs, strategy: &str, enclave_dir: &Path) -> AutoRecommendation {
    let models_dir = get_models_directory(enclave_dir);
    if strategy == "quality" {
        // Prioritize Quality: Preferred Lakonik pi-H3 2-Step DWD pair + optional highest-precision vanilla H3
        let (selected_quant, size) = if specs.gpu_vram_gb >= 64.0 {
            ("fl2va_bf16", 61.73)
        } else if specs.gpu_vram_gb >= 40.0 {
            ("fl2va_pruned_bf16", 37.46)
        } else if specs.gpu_vram_gb >= 32.0 {
            ("fl2va_int8_convrot", 31.70)
        } else {
            ("fl2va_pruned_int8_convrot", 19.53)
        };

        let mut selected = vec![
            SelectedModelPlan {
                model_id: "minimax-h3-pi-2step-dwd".to_string(),
                model_name: "Lakonik pi-H3 2-Step DWD (Preferred)".to_string(),
                modality: "Video".to_string(),
                quant_id: "pi_h3_2step_dwd_int8_convrot".to_string(),
                filename: "pi_h3_2step_dwd_adapter_int8_convrot.safetensors".to_string(),
                precision: "INT8 ConvRot 2-Step DWD Adapter".to_string(),
                size_gb: 2.09,
                download_url: "https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_2step_dwd_adapter_int8_convrot.safetensors".to_string(),
                is_downloaded: check_model_downloaded("minimax-h3", "pi_h3_2step_dwd_adapter_int8_convrot.safetensors", &models_dir),
            },
            SelectedModelPlan {
                model_id: "minimax-h3-pi-2step-dwd".to_string(),
                model_name: "MiniMax-H3 FL2VA Base DiT (Shared)".to_string(),
                modality: "Video".to_string(),
                quant_id: "fl2va_pruned_int8_convrot".to_string(),
                filename: "minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
                precision: "INT8 ConvRot Base".to_string(),
                size_gb: 19.53,
                download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
                is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors", &models_dir),
            },
        ];

        let total_vram = if selected_quant != "fl2va_pruned_int8_convrot" {
            let fname = format!("minimax_h3_{}.safetensors", selected_quant);
            selected.push(SelectedModelPlan {
                model_id: "minimax-h3".to_string(),
                model_name: "MiniMax-H3 Vanilla Studio".to_string(),
                modality: "Video".to_string(),
                quant_id: selected_quant.to_string(),
                filename: fname.clone(),
                precision: "Studio Quality INT8/BF16".to_string(),
                size_gb: size,
                download_url: format!("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/{}", fname),
                is_downloaded: check_model_downloaded("minimax-h3", &fname, &models_dir),
            });
            size
        } else {
            21.6
        };

        AutoRecommendation {
            strategy: "quality".to_string(),
            title: "Prioritize Quality Mode (pi-H3 Preferred + Studio Base)".to_string(),
            description: "Installs preferred Lakonik pi-H3 2-Step DWD for fast 2-step cinema renders alongside the highest precision vanilla MiniMax-H3 weights your GPU can hold.".to_string(),
            selected_models: selected,
            total_vram_required_gb: total_vram,
            fits_in_vram: specs.gpu_vram_gb >= total_vram,
        }
    } else {
        // Prioritize Parallelism (Recommended Standard): Lakonik pi-H3 + ACE Music V1 Flash + Ming 3.0 TTS
        let total_size: f64 = 2.09 + 19.53 + 5.88 + 2.96;

        let selected = vec![
            SelectedModelPlan {
                model_id: "minimax-h3-pi-2step-dwd".to_string(),
                model_name: "Lakonik pi-H3 2-Step DWD (Recommended)".to_string(),
                modality: "Video".to_string(),
                quant_id: "pi_h3_2step_dwd_int8_convrot".to_string(),
                filename: "pi_h3_2step_dwd_adapter_int8_convrot.safetensors".to_string(),
                precision: "INT8 ConvRot 2-Step DWD".to_string(),
                size_gb: 2.09,
                download_url: "https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_2step_dwd_adapter_int8_convrot.safetensors".to_string(),
                is_downloaded: check_model_downloaded("minimax-h3", "pi_h3_2step_dwd_adapter_int8_convrot.safetensors", &models_dir),
            },
            SelectedModelPlan {
                model_id: "minimax-h3-pi-2step-dwd".to_string(),
                model_name: "MiniMax-H3 FL2VA Base DiT (Shared)".to_string(),
                modality: "Video".to_string(),
                quant_id: "fl2va_pruned_int8_convrot".to_string(),
                filename: "minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
                precision: "INT8 ConvRot Base".to_string(),
                size_gb: 19.53,
                download_url: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
                is_downloaded: check_model_downloaded("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors", &models_dir),
            },
            SelectedModelPlan {
                model_id: "ace-music-v1-flash".to_string(),
                model_name: "ACE Music V1 Flash (Recommended)".to_string(),
                modality: "Audio & Music".to_string(),
                quant_id: "acemusic_v1_flash_bf16".to_string(),
                filename: "dit/weights.safetensors".to_string(),
                precision: "BF16 48 kHz Stereo Music".to_string(),
                size_gb: 5.88,
                download_url: "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/resolve/main/dit/weights.safetensors".to_string(),
                is_downloaded: check_model_downloaded("ace-music-v1-flash", "dit/weights.safetensors", &models_dir),
            },
            SelectedModelPlan {
                model_id: "ming-3.0-tts-0.5b".to_string(),
                model_name: "Ming 3.0 TTS 0.5B (Recommended)".to_string(),
                modality: "Text-to-Speech".to_string(),
                quant_id: "ming_3_0_tts_0_5b_bf16".to_string(),
                filename: "model.safetensors".to_string(),
                precision: "BF16 Voice Cloning & TTS".to_string(),
                size_gb: 2.96,
                download_url: "https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B/resolve/main/model.safetensors".to_string(),
                is_downloaded: check_model_downloaded("ming-3.0-tts-0.5b", "model.safetensors", &models_dir),
            },
        ];

        AutoRecommendation {
            strategy: "parallelism".to_string(),
            title: "RTI Recommended Standard (pi-H3 + ACE Music Flash + Ming TTS)".to_string(),
            description: "Installs the recommended RTI studio trio: Lakonik pi-H3 for synced video+audio, ACE Music V1 Flash for 48 kHz stereo scores, and Ming 3.0 TTS for zero-shot voice cloning.".to_string(),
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
    } else if lower_family.contains("pi-4step-dwd") || lower_family.contains("4step-dwd") || lower_family.contains("4step_dwd") {
        let pih3_4 = catalog.models.iter().find(|m| m.id == "minimax-h3-pi-4step-dwd")
            .ok_or_else(|| "Lakonik pi-H3 4-Step DWD model definition not found".to_string())?;

        let adapter = pih3_4.quants.iter().find(|q| q.quant_id == "pi_h3_4step_dwd_int8_convrot")
            .cloned().ok_or_else(|| "pi-H3 4-step DWD adapter quant not found".to_string())?;

        let companions: Vec<ModelQuant> = pih3_4.quants.iter()
            .filter(|q| q.quant_id != adapter.quant_id)
            .cloned()
            .collect();

        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Selected High-Fidelity Lakonik pi-H3 4-Step DWD adapter ({:.2} GB) + shared MiniMax-H3 FL2VA INT8 base & Qwen3-VL/VAE companions for sharper textures and stronger motion coherence without Video VAE decoding.",
            specs.gpu_name, specs.gpu_vram_gb, adapter.size_gb
        );

        Ok(AutoDownloadPlan {
            family: "minimax-h3-pi-4step-dwd".to_string(),
            fast_prototyping_quant: adapter.clone(),
            studio_quality_quant: adapter,
            companion_files: companions,
            explanation,
        })
    } else if lower_family.contains("pi-h3") || lower_family.contains("pi_h3") || lower_family.contains("dwd") {
        let pih3 = catalog.models.iter().find(|m| m.id == "minimax-h3-pi-2step-dwd")
            .ok_or_else(|| "Lakonik pi-H3 2-Step DWD model definition not found".to_string())?;

        let adapter = pih3.quants.iter().find(|q| q.quant_id == "pi_h3_2step_dwd_int8_convrot")
            .cloned().ok_or_else(|| "pi-H3 2-step DWD adapter quant not found".to_string())?;

        // Include required base DiT + Qwen3-VL + Audio VAE + optional Video VAE as companions so
        // both UI 1-Click Install and headless bootstrap install the complete pi-H3 stack.
        let companions: Vec<ModelQuant> = pih3.quants.iter()
            .filter(|q| q.quant_id != adapter.quant_id)
            .cloned()
            .collect();

        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Selected Preferred Lakonik pi-H3 2-Step DWD adapter ({:.2} GB) + shared MiniMax-H3 FL2VA INT8 base & Qwen3-VL/VAE companions for 10x faster 2-step video+audio generation.",
            specs.gpu_name, specs.gpu_vram_gb, adapter.size_gb
        );

        Ok(AutoDownloadPlan {
            family: "minimax-h3-pi-2step-dwd".to_string(),
            fast_prototyping_quant: adapter.clone(),
            studio_quality_quant: adapter,
            companion_files: companions,
            explanation,
        })
    } else if lower_family.contains("fastvideo") || lower_family.contains("fasth3") {
        let fv = catalog.models.iter().find(|m| m.id == "minimax-h3-fastvideo")
            .ok_or_else(|| "FastVideo FastH3 model definition not found".to_string())?;

        let proto = fv.quants.iter().find(|q| q.quant_id == "fasth3_8step_pruned_int8_convrot")
            .or_else(|| fv.quants.iter().find(|q| q.quant_id.contains("int8")))
            .cloned().ok_or_else(|| "FastVideo quant not found".to_string())?;

        let quality = if specs.gpu_vram_gb >= 40.0 {
            fv.quants.iter().find(|q| q.quant_id.contains("bf16"))
                .cloned().unwrap_or_else(|| proto.clone())
        } else {
            proto.clone()
        };

        let companions: Vec<ModelQuant> = fv.quants.iter()
            .filter(|q| q.recommended_for.as_deref() == Some("companion"))
            .cloned().collect();

        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Paired FastVideo FastH3 8-Step Distilled ({:.1} GB) with Video Sparse Attention and shared Qwen3-VL/VAE companions for 5x faster generation and synchronized audio.",
            specs.gpu_name, specs.gpu_vram_gb, proto.size_gb
        );

        Ok(AutoDownloadPlan {
            family: "minimax-h3-fastvideo".to_string(),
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
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Paired Vanilla MiniMax-H3 Pruned INT8 ({:.1} GB) for fast scene blocking and Unpruned INT8 ConvRot ({:.1} GB) for studio cinema takes (+ VAE & Qwen3-VL companions).",
            specs.gpu_name, specs.gpu_vram_gb, proto.size_gb, quality.size_gb
        );

        Ok(AutoDownloadPlan {
            family: "minimax-h3".to_string(),
            fast_prototyping_quant: proto,
            studio_quality_quant: quality,
            companion_files: companions,
            explanation,
        })
    } else if lower_family.contains("sensenova") || lower_family == "image" {
        let sn = catalog.models.iter().find(|m| m.id == "sensenova-u1.6-8b-mot")
            .ok_or_else(|| "SenseNova-U1.6 model definition not found".to_string())?;

        let proto = sn.quants.iter().find(|q| q.quant_id == "sensenova_u16_int8_convrot")
            .cloned().unwrap_or_else(|| sn.quants[0].clone());

        let quality = if specs.gpu_vram_gb >= 48.0 {
            sn.quants.iter().find(|q| q.quant_id == "sensenova_u16_bf16")
                .cloned().unwrap_or_else(|| proto.clone())
        } else {
            proto.clone()
        };

        let companions: Vec<ModelQuant> = sn
            .quants
            .iter()
            .filter(|q| q.recommended_for.as_deref() == Some("companion"))
            .cloned()
            .collect();

        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Selected SenseNova-U1.6-8B-MoT ({:.2} GB) + 4-step & 8-step distilled .safetensors LoRAs for pure-Rust Candle text-to-image (up to 4K) and multi-reference image editing.",
            specs.gpu_name, specs.gpu_vram_gb, quality.size_gb
        );

        Ok(AutoDownloadPlan {
            family: "sensenova-u1.6-8b-mot".to_string(),
            fast_prototyping_quant: proto,
            studio_quality_quant: quality,
            companion_files: companions,
            explanation,
        })
    } else if lower_family.contains("ace-music") || lower_family.contains("acemusic") || lower_family == "music" {
        let flash = catalog.models.iter().find(|m| m.id == "ace-music-v1-flash")
            .ok_or_else(|| "ACE Music V1 Flash model definition not found".to_string())?;

        let quant = flash.quants[0].clone();
        let companions: Vec<ModelQuant> = flash
            .quants
            .iter()
            .filter(|q| q.recommended_for.as_deref() == Some("companion"))
            .cloned()
            .collect();
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Selected ACE Music V1 Flash FlowText2Music DiT ({:.2} GB) + Looped Qwen3.5-2B LM (3.90 GB) + EAR_VAE2 48 kHz SpecDecoder (0.72 GB) — 100% pure-Rust .safetensors music synthesis.",
            specs.gpu_name, specs.gpu_vram_gb, quant.size_gb
        );

        Ok(AutoDownloadPlan {
            family: "ace-music-v1-flash".to_string(),
            fast_prototyping_quant: quant.clone(),
            studio_quality_quant: quant,
            companion_files: companions,
            explanation,
        })
    } else if lower_family.contains("ace-step") || lower_family.contains("acestep") {
        let ace = catalog.models.iter().find(|m| m.id == "ace-step-1.5")
            .ok_or_else(|| "ACE-Step 1.5 model definition not found".to_string())?;

        let quant = ace.quants[0].clone();
        let companions: Vec<ModelQuant> = ace
            .quants
            .iter()
            .filter(|q| q.recommended_for.as_deref() == Some("companion"))
            .cloned()
            .collect();
        let explanation = format!(
            "Hardware Auto-Detection ({} with {:.1} GB VRAM): Selected ACE-Step 1.5 Turbo DiT ({:.2} GB) + Qwen3-Embedding-0.6B (1.19 GB) + AutoencoderOobleck 48 kHz Stereo VAE (0.34 GB) — 100% pure-Rust .safetensors music synthesis.",
            specs.gpu_name, specs.gpu_vram_gb, quant.size_gb
        );

        Ok(AutoDownloadPlan {
            family: "ace-step-1.5".to_string(),
            fast_prototyping_quant: quant.clone(),
            studio_quality_quant: quant,
            companion_files: companions,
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
        Err(format!("Unknown model family: {}. Supported: minimax-h3-pi-2step-dwd (pi-h3), minimax-h3, minimax-h3-fastvideo, ace-step-1.5, wan-2.1, ming-3.0-tts-0.5b, ltx-video", family))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_specs(vram_gb: f64) -> SystemSpecs {
        SystemSpecs {
            gpu_name: "Test GPU".to_string(),
            gpu_vram_gb: vram_gb,
            gpu_vram_formatted: format!("{:.0} GB", vram_gb),
            cpu_name: "Test CPU".to_string(),
            cpu_cores: 16,
            ram_total_gb: 64.0,
            ram_formatted: "64 GB".to_string(),
            disk_total_gb: 1000.0,
            disk_free_gb: 500.0,
            disk_formatted: "500 GB free".to_string(),
        }
    }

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

    #[test]
    fn test_catalog_lists_pi_h3_first_and_preferred_alongside_vanilla_and_fasth3() {
        let temp_dir = std::env::temp_dir().join("rti_test_catalog_pi_h3");
        let specs = mock_specs(32.0);
        let catalog = get_model_catalog(&specs, &temp_dir);

        assert!(!catalog.models.is_empty());
        // pi-H3 2-Step DWD must be first and marked preferred
        let first = &catalog.models[0];
        assert_eq!(first.id, "minimax-h3-pi-2step-dwd");
        assert!(first.is_preferred);
        assert!(first.quants.iter().any(|q| q.filename == "pi_h3_2step_dwd_adapter_int8_convrot.safetensors"));
        assert!(first.quants.iter().any(|q| q.filename == "minimax_h3_fl2va_pruned_int8_convrot.safetensors"));

        // Vanilla MiniMax-H3 and FastVideo FastH3 must both remain downloadable
        let vanilla = catalog.models.iter().find(|m| m.id == "minimax-h3").expect("vanilla minimax-h3 present");
        assert!(!vanilla.is_preferred);
        let fasth3 = catalog.models.iter().find(|m| m.id == "minimax-h3-fastvideo").expect("fastvideo fasth3 present");
        assert!(!fasth3.is_preferred);

        // Enforce strict .safetensors-only policy across the entire catalog
        for m in &catalog.models {
            for q in &m.quants {
                assert!(q.filename.ends_with(".safetensors"), "Non-safetensors weight found: {}", q.filename);
                assert!(q.download_url.ends_with(".safetensors"), "Non-safetensors URL found: {}", q.download_url);
            }
        }
    }

    #[test]
    fn test_auto_download_plans_distinguish_pi_h3_vanilla_and_fasth3() {
        let temp_dir = std::env::temp_dir().join("rti_test_plans_pi_h3");
        let specs = mock_specs(32.0);

        let pi_plan = get_auto_download_plan("minimax-h3-pi-2step-dwd", &specs, &temp_dir).unwrap();
        assert_eq!(pi_plan.family, "minimax-h3-pi-2step-dwd");
        assert_eq!(pi_plan.fast_prototyping_quant.quant_id, "pi_h3_2step_dwd_int8_convrot");
        assert!(pi_plan.companion_files.iter().any(|q| q.quant_id == "fl2va_pruned_int8_convrot"));
        assert!(pi_plan.companion_files.iter().any(|q| q.quant_id == "qwen3vl_32b_minimax_h3_int8_convrot"));
        assert!(pi_plan.companion_files.iter().any(|q| q.quant_id == "minimax_h3_audio_vae_fp32"));

        let pi_alias_plan = get_auto_download_plan("pi-h3", &specs, &temp_dir).unwrap();
        assert_eq!(pi_alias_plan.family, "minimax-h3-pi-2step-dwd");

        // Regression check: minimax-h3-fastvideo must resolve to fastvideo, NOT vanilla minimax-h3!
        let fast_plan = get_auto_download_plan("minimax-h3-fastvideo", &specs, &temp_dir).unwrap();
        assert_eq!(fast_plan.family, "minimax-h3-fastvideo");
        assert_eq!(fast_plan.fast_prototyping_quant.quant_id, "fasth3_8step_pruned_int8_convrot");
        assert!(fast_plan.companion_files.iter().any(|q| q.quant_id == "qwen3vl_32b_minimax_h3_int8_convrot"));

        let vanilla_plan = get_auto_download_plan("minimax-h3", &specs, &temp_dir).unwrap();
        assert_eq!(vanilla_plan.family, "minimax-h3");
        assert_eq!(vanilla_plan.fast_prototyping_quant.quant_id, "fl2va_pruned_int8_convrot");
    }

    #[test]
    fn test_auto_mode_recommendation_prefers_pi_h3() {
        let temp_dir = std::env::temp_dir().join("rti_test_automode_pi_h3");
        let specs = mock_specs(32.0);
        let par = get_auto_mode_recommendation(&specs, "parallelism", &temp_dir);
        assert_eq!(par.selected_models[0].model_id, "minimax-h3-pi-2step-dwd");
        assert_eq!(par.selected_models[0].quant_id, "pi_h3_2step_dwd_int8_convrot");

        let qual = get_auto_mode_recommendation(&specs, "quality", &temp_dir);
        assert_eq!(qual.selected_models[0].model_id, "minimax-h3-pi-2step-dwd");
    }

    #[test]
    fn test_acestep_1_5_catalog_and_download_plan_strictly_safetensors() {
        let temp_dir = std::env::temp_dir().join("rti_test_acestep_catalog");
        let specs = mock_specs(24.0);
        let plan = get_auto_download_plan("ace-step-1.5", &specs, &temp_dir).unwrap();
        assert_eq!(plan.family, "ace-step-1.5");
        assert_eq!(plan.fast_prototyping_quant.filename, "acestep_v15_turbo.safetensors");
        assert_eq!(plan.companion_files.len(), 2);
        assert!(plan.companion_files.iter().any(|q| q.filename == "acestep_qwen3_embedding_0.6b.safetensors"));
        assert!(plan.companion_files.iter().any(|q| q.filename == "acestep_oobleck_vae.safetensors"));
        for q in std::iter::once(&plan.fast_prototyping_quant).chain(plan.companion_files.iter()) {
            assert!(q.filename.ends_with(".safetensors"));
            assert!(q.download_url.ends_with(".safetensors"));
        }
    }

    #[test]
    fn test_sensenova_u16_catalog_and_download_plan_strictly_safetensors() {
        let temp_dir = std::env::temp_dir().join("rti_test_sensenova_catalog");
        let specs_24 = mock_specs(24.0);
        let plan_24 = get_auto_download_plan("sensenova-u1.6-8b-mot", &specs_24, &temp_dir).unwrap();
        assert_eq!(plan_24.family, "sensenova-u1.6-8b-mot");
        assert_eq!(
            plan_24.fast_prototyping_quant.filename,
            "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors"
        );
        assert_eq!(
            plan_24.studio_quality_quant.filename,
            "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors"
        );
        assert!(plan_24.companion_files.iter().any(|q| q.filename == "SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors"));
        assert!(plan_24.companion_files.iter().any(|q| q.filename == "SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors"));

        let specs_128 = mock_specs(128.0);
        let plan_128 = get_auto_download_plan("sensenova", &specs_128, &temp_dir).unwrap();
        assert_eq!(plan_128.studio_quality_quant.filename, "SenseNova-U1.6-BF16.safetensors");
        for q in std::iter::once(&plan_128.fast_prototyping_quant)
            .chain(std::iter::once(&plan_128.studio_quality_quant))
            .chain(plan_128.companion_files.iter())
        {
            assert!(q.filename.ends_with(".safetensors"));
            assert!(q.download_url.ends_with(".safetensors"));
        }
    }
}

