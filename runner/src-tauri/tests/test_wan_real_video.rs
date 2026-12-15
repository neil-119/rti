//! Tests live video generation with Wan 2.1 in pure Rust Candle on NVIDIA RTX 5090.

use std::path::PathBuf;
use candle_core::{DType, Device};
use rti_runner::inference::wan_pipeline::Wan2_1RealPipeline;

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_wan_real_video_generation() {
    #[cfg(feature = "cuda")]
    let dev = Device::new_cuda(0).expect("CUDA device 0 required");
    #[cfg(not(feature = "cuda"))]
    let dev = Device::Cpu;

    let dtype = DType::F32;
    let model_dir = PathBuf::from(r"c:\repos\rti\models\wan-2.1");
    let output_mp4 = PathBuf::from(r"c:\repos\rti\sample_output\wan_rust_clip.mp4");

    println!("=== Testing Pure Rust Wan 2.1 Pipeline on {:?} ===", dev);

    let pipeline = Wan2_1RealPipeline::load(&model_dir, &dev, dtype)
        .expect("Failed to load Wan 2.1 pipeline");

    let prompt = "a cinematic photorealistic shot of an astronaut riding a horse on Mars, red rocky landscape, sunset, 4k";
    let negative_prompt: Option<&str> = Some("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多");

    // Diagnostic run with 2 steps
    let result = pipeline.generate(
        prompt,
        negative_prompt,
        480, // width
        272, // height
        8,   // num_frames
        2,   // steps
        3.5, // guidance_scale
        42,  // seed
        &output_mp4,
    ).expect("Wan 2.1 video generation failed");

    println!("SUCCESS! Generated: {:?}", result);
    assert!(output_mp4.exists(), "Output MP4 should exist");
    let meta = std::fs::metadata(&output_mp4).unwrap();
    println!("MP4 file size: {} bytes", meta.len());
    assert!(meta.len() > 1000, "Output MP4 should not be empty");

    let ffmpeg_bin = if std::path::Path::new(r"C:\bin\ffmpeg.exe").exists() {
        r"C:\bin\ffmpeg.exe"
    } else {
        "ffmpeg"
    };

    let frame_pat = PathBuf::from(r"c:\repos\rti\sample_output\wan_rust_frame_v16_%02d.png");
    let _ = std::process::Command::new(ffmpeg_bin)
        .args(&[
            "-y",
            "-i", output_mp4.to_str().unwrap(),
            "-vf", "fps=16",
            frame_pat.to_str().unwrap(),
        ])
        .output();
    println!("Extracted sample keyframe PNGs to sample_output/wan_rust_frame_v16_*.png");
}
