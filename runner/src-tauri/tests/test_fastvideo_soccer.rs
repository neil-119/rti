use std::path::{Path, PathBuf};
use std::process::Command;
use candle_core::Device;
use rti_runner::inference::minimax_fastvideo::{MiniMaxFastVideoConfig, MiniMaxFastVideoPipeline};
use rti_runner::inference::GenerationRequest;
use rti_runner::model_store::ModelManifest;

fn extract_mid_frame(video_path: &Path, output_frame: &Path) {
    let ffmpeg_bin = if Path::new(r"C:\bin\ffmpeg.exe").exists() {
        r"C:\bin\ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    let status = Command::new(ffmpeg_bin)
        .args([
            "-nostdin",
            "-y",
            "-ss",
            "0.5",
            "-i",
            video_path.to_str().unwrap(),
            "-vframes",
            "1",
            "-q:v",
            "1",
            output_frame.to_str().unwrap(),
        ])
        .status()
        .expect("ffmpeg extract frame");
    assert!(status.success(), "ffmpeg extract frame failed");
    assert!(output_frame.exists(), "extracted frame must exist");
}

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_soccer_generation_fastvideo() {
    let out_dir = PathBuf::from(r"C:\repos\rti\sample_output");
    std::fs::create_dir_all(&out_dir).expect("Create sample_output dir");

    let soccer_prompt = "Photorealistic cinematic shot of an athletic person in sports attire powerfully kicking a soccer ball on a lush green stadium pitch at sunset golden hour, dynamic action camera angle".to_string();

    println!("\n=======================================================");
    println!(">>> Testing MiniMax H3 FastVideo (FastH3): Soccer Kick Scene");
    println!("=======================================================");

    let mm_model_path = PathBuf::from(r"C:\repos\rti\models\minimax-h3\minimax_h3_fl2va_pruned_int8_convrot.safetensors");
    let safetensor_files = if mm_model_path.exists() {
        vec![mm_model_path.clone()]
    } else {
        vec![]
    };

    let manifest = ModelManifest {
        model_id: "minimax-h3-fastvideo".into(),
        directory: PathBuf::from(r"C:\repos\rti\models\minimax-h3"),
        safetensor_files,
        total_bytes: 0,
        available_quants: vec![],
        active_quant: Some("int8".to_string()),
        is_valid: true,
    };

    let mut pipe = MiniMaxFastVideoPipeline::new_with_lock(
        MiniMaxFastVideoConfig::default(),
        manifest,
        Device::Cpu,
        true,
    )
    .expect("Init MiniMaxFastVideoPipeline");
    pipe.unlock_execution();

    let req = GenerationRequest {
        prompt: soccer_prompt.clone(),
        negative_prompt: None,
        seed: Some(88),
        num_frames: Some(24),
        width: Some(960),
        height: Some(544),
        steps: Some(8), // 8-step DMD2 distilled sampling
        guidance_scale: Some(6.0),
        audio: Some(true), // Synchronized audio
        duration: Some(0.7), // 1 chunk (17 frames @ 24fps) for rapid 8-step test verification
        ..Default::default()
    };

    let res = pipe.generate_to_file(&req, &out_dir).expect("FastVideo Soccer Generation");
    let generated_file = out_dir.join(&res.asset_filename);
    assert!(generated_file.exists(), "Generated video must exist");

    let canonical_file = out_dir.join("soccer_fastvideo_fasth3.mp4");
    std::fs::copy(&generated_file, &canonical_file).expect("copy fastvideo soccer");

    let frame_path = out_dir.join("soccer_fastvideo_fasth3_frame.png");
    extract_mid_frame(&canonical_file, &frame_path);

    println!("  [FastVideo FastH3] Video generated successfully: {}", canonical_file.display());
    println!("  [FastVideo FastH3] Video file size: {} bytes", std::fs::metadata(&canonical_file).unwrap().len());
    println!("  [FastVideo FastH3] Mid-frame extracted: {}", frame_path.display());
}
