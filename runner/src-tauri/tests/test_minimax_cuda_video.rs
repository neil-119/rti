use std::path::{Path, PathBuf};
use std::process::Command;
use candle_core::Device;
use rti_runner::inference::minimax_h3::{MiniMaxH3Config, MiniMaxH3Pipeline};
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
fn test_generate_minimax_clip_on_cuda() {
    let out_dir = PathBuf::from(r"C:\repos\rti\sample_output");
    std::fs::create_dir_all(&out_dir).unwrap();

    let prompt = "Photorealistic cinematic shot of an athletic woman in sports attire powerfully kicking a soccer ball on a lush green stadium pitch at golden hour, dynamic action camera angle".to_string();

    #[cfg(feature = "cuda")]
    let dev = Device::new_cuda(0).expect("Candle CUDA device on RTX 5090");
    #[cfg(not(feature = "cuda"))]
    let dev = Device::Cpu;

    println!("Initialized Candle Device: {:?}", dev);
    assert!(dev.is_cuda(), "Expected CUDA device for GPU acceleration");

    let mm_model_path = PathBuf::from(r"C:\repos\rti\models\minimax-h3\minimax_h3_fl2va_pruned_int8_convrot.safetensors");
    assert!(mm_model_path.exists(), "MiniMax H3 model file must exist");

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
        dev,
        true,
    )
    .expect("Init MiniMaxH3 Pipeline on CUDA");

    pipe.unlock();

    let req = GenerationRequest {
        prompt: prompt.clone(),
        negative_prompt: None,
        seed: Some(42),
        num_frames: Some(24),
        width: Some(640),
        height: Some(360),
        steps: Some(4),
        guidance_scale: Some(7.5),
        ..Default::default()
    };

    println!("Starting MiniMax H3 video generation on CUDA...");
    let t0 = std::time::Instant::now();
    let res = pipe.generate_to_file(&req, &out_dir).expect("MiniMax generation failed");
    let elapsed = t0.elapsed();
    println!("Generation completed in {:.2?}!", elapsed);

    let generated_file = out_dir.join(&res.asset_filename);
    let canonical_file = out_dir.join("minimax_cuda_clip.mp4");
    std::fs::copy(&generated_file, &canonical_file).expect("copy canonical video");

    let frame_path = out_dir.join("minimax_cuda_clip_frame.png");
    extract_mid_frame(&canonical_file, &frame_path);

    println!("Generated video: {}", canonical_file.display());
    println!("Extracted frame: {}", frame_path.display());
}
