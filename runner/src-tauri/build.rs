fn main() {
    if std::env::var_os("CARGO_FEATURE_DESKTOP").is_some() {
        println!("cargo:rerun-if-changed=../ui");
        tauri_build::build();
    }

    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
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
