//! Fast End-to-End Pure Rust Candle Video Generation Smoke Test on NVIDIA RTX 5090.

use std::path::PathBuf;
use candle_core::Device;
use rti_runner::inference::minimax_pipeline::generate_minimax_h3_video;

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_minimax_pure_rust_smoke_pipeline() {
    let device = Device::new_cuda(0).expect("NVIDIA CUDA device required for RTX 5090 inference");
    let model_dir = PathBuf::from("C:\\repos\\rti\\models\\minimax-h3");
    let output_mp4 = PathBuf::from("C:\\repos\\rti\\sample_output\\minimax_smoke.mp4");

    let dit_path = model_dir.join("minimax_h3_fl2va_pruned_int8_convrot.safetensors");
    if !dit_path.exists() {
        eprintln!("MiniMax weights not found at {:?}, skipping", model_dir);
        return;
    }

    let prompt = "a cinematic shot of a female soccer player running and kicking a soccer ball into the goal";
    let steps = 1;

    let res = generate_minimax_h3_video(prompt, &model_dir, &output_mp4, steps, 0)
        .expect("Pure Rust MiniMax H3 smoke video pipeline should succeed");

    assert!(res.exists(), "Output MP4 video must exist");
    let file_size = std::fs::metadata(&res).unwrap().len();
    println!("Generated pure Rust smoke MP4 file size: {} bytes", file_size);
    assert!(file_size > 10_000, "Output MP4 video must have non-trivial size");
}
