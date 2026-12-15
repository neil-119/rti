//! Generates a cinematic close-up of a woman applying makeup using pure Rust MiniMax H3 on CUDA.

use std::path::PathBuf;
use rti_runner::inference::minimax_pipeline::generate_minimax_h3_video;

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_minimax_makeup_video() {
    let model_dir = PathBuf::from("C:\\repos\\rti\\models\\minimax-h3");
    let output_mp4 = PathBuf::from("C:\\repos\\rti\\sample_output\\woman_makeup.mp4");

    let prompt = "a cinematic photorealistic close up of a woman's face as she puts on makeup in front of a vanity mirror, soft warm lighting, detailed skin texture, natural eye makeup, 4k";
    let steps = 20;

    let res = generate_minimax_h3_video(prompt, &model_dir, &output_mp4, steps, 0)
        .expect("Pure Rust MiniMax H3 video generation pipeline should succeed");

    assert!(res.exists(), "Output MP4 video must exist");
    let file_size = std::fs::metadata(&res).unwrap().len();
    println!("Generated pure Rust makeup MP4 file size: {} bytes", file_size);
    assert!(file_size > 100_000, "Output MP4 video must have non-trivial size (>100KB)");
}
