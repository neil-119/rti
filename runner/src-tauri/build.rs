fn main() {
    if std::env::var_os("CARGO_FEATURE_DESKTOP").is_some() {
        println!("cargo:rerun-if-changed=../ui");
        tauri_build::build();
    }

    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        println!("cargo:rerun-if-changed=src/inference/kernels/seedvr2_vae.cu");
        if let Ok(out_dir) = std::env::var("OUT_DIR") {
            let out_path = std::path::PathBuf::from(&out_dir);
            let cu_path = std::path::PathBuf::from("src/inference/kernels/seedvr2_vae.cu");
            let ptx_path = out_path.join("seedvr2_vae.ptx");

            // Locate nvcc (CUDA_PATH, CUDA_HOME, /usr/local/cuda, or PATH)
            let nvcc_candidates: Vec<std::path::PathBuf> = [
                std::env::var_os("CUDA_PATH").map(|p| {
                    let b = std::path::PathBuf::from(p).join("bin");
                    if cfg!(windows) { b.join("nvcc.exe") } else { b.join("nvcc") }
                }),
                std::env::var_os("CUDA_HOME").map(|p| {
                    let b = std::path::PathBuf::from(p).join("bin");
                    if cfg!(windows) { b.join("nvcc.exe") } else { b.join("nvcc") }
                }),
                Some(std::path::PathBuf::from("/usr/local/cuda/bin/nvcc")),
                Some(std::path::PathBuf::from(if cfg!(windows) { "nvcc.exe" } else { "nvcc" })),
            ]
            .into_iter()
            .flatten()
            .collect();

            let nvcc_bin = nvcc_candidates
                .into_iter()
                .find(|p| p.is_file() || p.components().count() == 1)
                .unwrap_or_else(|| std::path::PathBuf::from("nvcc"));

            let status = std::process::Command::new(&nvcc_bin)
                .args([
                    "--ptx",
                    "-O3",
                    "-arch=compute_80",
                    cu_path.to_str().expect("valid cu path"),
                    "-o",
                    ptx_path.to_str().expect("valid ptx path"),
                ])
                .status()
                .unwrap_or_else(|e| {
                    panic!(
                        "Failed to invoke nvcc ({:?}) to compile SeedVR2 VAE CUDA kernels: {}",
                        nvcc_bin, e
                    )
                });
            if !status.success() {
                panic!(
                    "nvcc failed to compile {} (exit status {:?})",
                    cu_path.display(),
                    status.code()
                );
            }
        }

        if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
            let bin_x64 = std::path::PathBuf::from(&cuda_path).join("bin").join("x64");
            if let Ok(out_dir) = std::env::var("OUT_DIR") {
                // OUT_DIR is target/<profile>/build/<pkg>/out -> parent 3x is target/<profile>
                let out_path = std::path::PathBuf::from(out_dir);
                if let Some(profile_dir) = out_path.ancestors().nth(3) {
                    let deps_dir = profile_dir.join("deps");
                    for dll in &[
                        "cublas64_13.dll",
                        "cublasLt64_13.dll",
                        "cudart64_13.dll",
                        "curand64_10.dll",
                        "nvrtc64_130_0.dll",
                        "nvrtc-builtins64_130.dll",
                    ] {
                        let src = bin_x64.join(dll);
                        if src.exists() {
                            for dst_dir in &[profile_dir.to_path_buf(), deps_dir.clone()] {
                                let dst = dst_dir.join(dll);
                                if !dst.exists() {
                                    let _ = std::fs::copy(&src, &dst);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
