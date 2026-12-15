use serde::{Deserialize, Serialize};
use std::path::Path;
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

static CACHED_SPECS: Mutex<Option<SystemSpecs>> = Mutex::new(None);

/// Detects local GPU, CPU, RAM, and disk specs once and caches them per process.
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

    // SAFETY: `status` has valid `dwLength` initialized to `size_of::<MEMORYSTATUSEX>()` and
    // is a stack-allocated writable struct whose lifetime spans the synchronous Win32 call.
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

    // SAFETY: `wide` is NUL-terminated UTF-16 and all three output pointers reference valid mutable u64 locals.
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
fn detect_disk_unix(enclave_dir: &Path) -> (f64, f64) {
    let target = if enclave_dir.exists() {
        enclave_dir
    } else {
        Path::new("/")
    };
    let Ok(c_path) = std::ffi::CString::new(target.to_string_lossy().as_bytes()) else {
        return (0.0, 0.0);
    };
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::zeroed();
    // SAFETY: `c_path` is a valid NUL-terminated path and `stat` is a writable `statvfs` buffer.
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), stat.as_mut_ptr()) };
    if rc != 0 {
        return (0.0, 0.0);
    }
    // SAFETY: `statvfs` succeeded (`rc == 0`) so the `stat` struct is fully initialized.
    let st = unsafe { stat.assume_init() };
    let frsize = if st.f_frsize > 0 { st.f_frsize as f64 } else { st.f_bsize as f64 };
    let total_bytes = (st.f_blocks as f64) * frsize;
    let avail_bytes = (st.f_bavail as f64) * frsize;
    let total_gb = ((total_bytes / 1024.0 / 1024.0 / 1024.0) * 10.0).round() / 10.0;
    let free_gb = ((avail_bytes / 1024.0 / 1024.0 / 1024.0) * 10.0).round() / 10.0;
    (total_gb, free_gb)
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
        gpu_name,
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
