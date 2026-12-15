//! End-to-End Pure Rust Candle Video Generation Test on NVIDIA RTX 5090.

use std::path::PathBuf;
use rti_runner::inference::minimax_pipeline::generate_minimax_h3_video;

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_minimax_pure_rust_e2e_video() {
    let model_dir = PathBuf::from("C:\\repos\\rti\\models\\minimax-h3");
    let output_mp4 = PathBuf::from("C:\\repos\\rti\\sample_output\\minimax_pure_rust.mp4");

    let dit_path = model_dir.join("minimax_h3_fl2va_pruned_int8_convrot.safetensors");
    if !dit_path.exists() {
        eprintln!("MiniMax weights not found at {:?}, skipping", model_dir);
        return;
    }

    let prompt = "a cinematic shot of a female soccer player running and kicking a soccer ball into the goal";
    let steps = 20;

    let res = generate_minimax_h3_video(prompt, &model_dir, &output_mp4, steps, 0)
        .expect("Pure Rust MiniMax H3 video generation pipeline should succeed");

    assert!(res.exists(), "Output MP4 video must exist");
    let file_size = std::fs::metadata(&res).unwrap().len();
    println!("Generated pure Rust MP4 file size: {} bytes", file_size);
    assert!(file_size > 100_000, "Output MP4 video must have non-trivial size (>100KB)");
}
