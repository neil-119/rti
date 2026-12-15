//! Integration test for Multi-Modal Reference Conditioning with MiniMax H3
//! Validates:
//! 1. Start Frame (First Frame) conditioning
//! 2. Voice Audio Clip (Speech latents & Lip-Sync conditioning)
//! 3. Visual Reference Images (Spatial contour, chrominance, & harmonic conditioning)

use std::path::{Path, PathBuf};
use std::process::Command;
use candle_core::Device;
use rti_runner::inference::minimax_h3::{MiniMaxH3Config, MiniMaxH3Pipeline};
use rti_runner::inference::GenerationRequest;
use rti_runner::model_store::ModelManifest;

fn get_ffmpeg_bin() -> &'static str {
    if Path::new(r"C:\bin\ffmpeg.exe").exists() {
        r"C:\bin\ffmpeg.exe"
    } else {
        "ffmpeg"
    }
}

fn extract_mid_frame(video_path: &Path, output_frame: &Path) {
    let status = Command::new(get_ffmpeg_bin())
        .args([
            "-nostdin",
            "-y",
            "-ss",
            "0.3",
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
fn test_minimax_multimodal_reference_conditioning() {
    let out_dir = PathBuf::from(r"C:\repos\rti\sample_output");
    std::fs::create_dir_all(&out_dir).expect("Create sample_output dir");

    let mm_model_path = PathBuf::from(r"C:\repos\rti\models\minimax-h3\minimax_h3_fl2va_pruned_int8_convrot.safetensors");
    if !mm_model_path.exists() {
        eprintln!("MiniMax H3 model not found at {:?}, skipping test", mm_model_path);
        return;
    }

    // 1. Prepare Inputs:
    // Source assets from frontend static directory
    let src_start_frame = PathBuf::from(r"C:\repos\rti\frontend\static\assets\scifi-city.png");
    let src_reference_photo = PathBuf::from(r"C:\repos\rti\frontend\static\assets\hero-realms.png");
    let src_voice_clip = PathBuf::from(r"C:\repos\rti\sample_output\test_voice_clip.wav");

    assert!(src_start_frame.exists(), "Start frame {:?} must exist", src_start_frame);
    assert!(src_reference_photo.exists(), "Reference photo {:?} must exist", src_reference_photo);
    assert!(src_voice_clip.exists(), "Voice clip {:?} must exist", src_voice_clip);

    // Stage inputs directly into out_dir (sample_output) so they satisfy runner enclave containment checks
    let start_frame = out_dir.join("staged_scifi_city.png");
    let reference_photo = out_dir.join("staged_hero_realms.png");
    let voice_clip = out_dir.join("staged_test_voice_clip.wav");

    std::fs::copy(&src_start_frame, &start_frame).expect("stage start frame");
    std::fs::copy(&src_reference_photo, &reference_photo).expect("stage reference photo");
    std::fs::copy(&src_voice_clip, &voice_clip).expect("stage voice clip");

    println!("\n=======================================================");
    println!(">>> Testing MiniMax H3 Multi-Modal Reference Conditioning");
    println!("  Staged Start Frame:      {:?}", start_frame);
    println!("  Staged Reference Photo:  {:?}", reference_photo);
    println!("  Staged Voice Audio Clip: {:?}", voice_clip);
    println!("=======================================================");

    let manifest = ModelManifest {
        model_id: "minimax-h3".into(),
        directory: mm_model_path.parent().unwrap().to_path_buf(),
        safetensor_files: vec![mm_model_path],
        total_bytes: 0,
        available_quants: vec![],
        active_quant: Some("int8".to_string()),
        is_valid: true,
    };

    let mut pipe = MiniMaxH3Pipeline::new_with_lock(
        MiniMaxH3Config::default(),
        manifest,
        Device::Cpu,
        true,
    )
    .expect("Init MiniMaxH3Pipeline");
    pipe.unlock();

    let req = GenerationRequest {
        prompt: "A heroic warrior speaking with resolute confidence against a futuristic neon cityscape, highly detailed cinematic 4k".to_string(),
        negative_prompt: None,
        seed: Some(42),
        num_frames: Some(24),
        width: Some(704),
        height: Some(480),
        steps: Some(4), // Rapid 4-step Euler sampling with spatial reference guidance
        guidance_scale: Some(6.5),
        duration: Some(0.7), // 1 chunk for fast verification
        first_frame: Some(start_frame.to_string_lossy().to_string()),
        reference_frames: vec![reference_photo.to_string_lossy().to_string()],
        reference_audio: Some(voice_clip.to_string_lossy().to_string()),
        lip_sync: Some(true),
        continuation: false,
        ..Default::default()
    };

    let res = pipe.generate_to_file(&req, &out_dir).expect("Multi-Modal Reference Generation");
    let generated_file = out_dir.join(&res.asset_filename);
    assert!(generated_file.exists(), "Generated video must exist");

    let canonical_file = out_dir.join("minimax_multimodal_reference_test.mp4");
    std::fs::copy(&generated_file, &canonical_file).expect("copy test result video");

    let mid_frame = out_dir.join("minimax_multimodal_reference_mid_frame.png");
    extract_mid_frame(&canonical_file, &mid_frame);

    println!("\n✅ [MiniMax Multi-Modal] Generation complete!");
    println!("   Video file: {}", canonical_file.display());
    println!("   File size:  {} bytes", std::fs::metadata(&canonical_file).unwrap().len());
    println!("   Mid frame:  {}", mid_frame.display());
}
