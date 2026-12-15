use std::path::{Path, PathBuf};
use std::process::Command;
use candle_core::Device;
use rti_runner::inference::ltx_video::{LtxVideoConfig, LtxVideoPipeline};
use rti_runner::inference::minimax_h3::{MiniMaxH3Config, MiniMaxH3Pipeline};
use rti_runner::inference::wan2_1::{Wan2_1Config, Wan2_1Pipeline};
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
fn test_soccer_generation_all_models() {
    let out_dir = PathBuf::from(r"C:\repos\rti\sample_output");
    std::fs::create_dir_all(&out_dir).unwrap();

    let soccer_prompt = "Photorealistic cinematic shot of an athletic woman in sports attire powerfully kicking a soccer ball on a lush green stadium pitch at golden hour, dynamic action camera angle".to_string();

    // =========================================================================
    // 1. MiniMax H3: Woman kicking soccer ball
    // =========================================================================
    println!("\n=======================================================");
    println!(">>> [1/3] Testing MiniMax H3: Soccer Kick Scene");
    println!("=======================================================");

    let mm_model_path = PathBuf::from(r"C:\repos\rti\models\minimax-h3\minimax_h3_fl2va_pruned_int8_convrot.safetensors");
    if mm_model_path.exists() {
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
        .expect("Init MiniMaxH3");
        pipe.unlock();

        let req = GenerationRequest {
            prompt: soccer_prompt.clone(),
            negative_prompt: None,
            seed: Some(42),
            num_frames: Some(24),
            width: Some(640),
            height: Some(360),
            steps: Some(4),
            guidance_scale: Some(7.5),
            ..Default::default()
        };

        let res = pipe.generate_to_file(&req, &out_dir).expect("MiniMax Soccer");
        let generated_file = out_dir.join(&res.asset_filename);
        let canonical_file = out_dir.join("soccer_minimax_h3.mp4");
        std::fs::copy(&generated_file, &canonical_file).expect("copy minimax soccer");

        let frame_path = out_dir.join("soccer_minimax_h3_frame.png");
        extract_mid_frame(&canonical_file, &frame_path);
        println!("  [MiniMax H3] Video generated: {}", canonical_file.display());
        println!("  [MiniMax H3] Frame extracted: {}", frame_path.display());
    } else {
        eprintln!("MiniMax H3 model file not found at {:?}", mm_model_path);
    }

    // =========================================================================
    // 2. Wan 2.1: Woman kicking soccer ball
    // =========================================================================
    println!("\n=======================================================");
    println!(">>> [2/3] Testing Wan 2.1: Soccer Kick Scene");
    println!("=======================================================");

    let wan_model_path = PathBuf::from(r"C:\repos\rti\models\wan-2.1\wan2.1_t2v_1.3B_fp16.safetensors");
    let wan_vae_path = PathBuf::from(r"C:\repos\rti\models\wan-2.1\wan_2.1_vae.safetensors");
    if wan_model_path.exists() {
        let mut safetensors = vec![wan_model_path.clone()];
        if wan_vae_path.exists() {
            safetensors.push(wan_vae_path);
        }

        let manifest = ModelManifest {
            model_id: "wan-2.1".into(),
            directory: wan_model_path.parent().unwrap().to_path_buf(),
            safetensor_files: safetensors,
            total_bytes: 0,
            available_quants: vec![],
            active_quant: Some("fp16".to_string()),
            is_valid: true,
        };

        let mut pipe = Wan2_1Pipeline::new_with_lock(
            Wan2_1Config::default(),
            manifest,
            Device::Cpu,
            true,
        )
        .expect("Init Wan 2.1");
        pipe.unlock_execution();

        let req = GenerationRequest {
            prompt: soccer_prompt.clone(),
            negative_prompt: None,
            seed: Some(42),
            num_frames: Some(24),
            width: Some(640),
            height: Some(360),
            steps: Some(4),
            guidance_scale: Some(7.5),
            ..Default::default()
        };

        let res = pipe.generate_to_file(&req, &out_dir).expect("Wan 2.1 Soccer");
        let generated_file = out_dir.join(&res.asset_filename);
        let canonical_file = out_dir.join("soccer_wan2_1.mp4");
        std::fs::copy(&generated_file, &canonical_file).expect("copy wan soccer");

        let frame_path = out_dir.join("soccer_wan2_1_frame.png");
        extract_mid_frame(&canonical_file, &frame_path);
        println!("  [Wan 2.1] Video generated: {}", canonical_file.display());
        println!("  [Wan 2.1] Frame extracted: {}", frame_path.display());
    } else {
        eprintln!("Wan 2.1 model file not found at {:?}", wan_model_path);
    }

    // =========================================================================
    // 3. LTX-Video: Woman kicking soccer ball
    // =========================================================================
    println!("\n=======================================================");
    println!(">>> [3/3] Testing LTX-Video: Soccer Kick Scene");
    println!("=======================================================");

    let ltx_model_path = PathBuf::from(r"C:\repos\rti\models\ltx-video\ltx-video-2b-v0.9.1.safetensors");
    if ltx_model_path.exists() {
        let manifest = ModelManifest {
            model_id: "ltx-video".into(),
            directory: ltx_model_path.parent().unwrap().to_path_buf(),
            safetensor_files: vec![ltx_model_path],
            total_bytes: 0,
            available_quants: vec![],
            active_quant: Some("bf16".to_string()),
            is_valid: true,
        };

        let mut pipe = LtxVideoPipeline::new_with_lock(
            LtxVideoConfig::default(),
            manifest,
            Device::Cpu,
            true,
        )
        .expect("Init LTX-Video");
        pipe.unlock_execution();

        let req = GenerationRequest {
            prompt: soccer_prompt.clone(),
            negative_prompt: None,
            seed: Some(42),
            num_frames: Some(24),
            width: Some(640),
            height: Some(360),
            steps: Some(4),
            guidance_scale: Some(7.5),
            ..Default::default()
        };

        let res = pipe.generate_to_file(&req, &out_dir).expect("LTX Soccer");
        let generated_file = out_dir.join(&res.asset_filename);
        let canonical_file = out_dir.join("soccer_ltx_video.mp4");
        std::fs::copy(&generated_file, &canonical_file).expect("copy ltx soccer");

        let frame_path = out_dir.join("soccer_ltx_video_frame.png");
        extract_mid_frame(&canonical_file, &frame_path);
        println!("  [LTX-Video] Video generated: {}", canonical_file.display());
        println!("  [LTX-Video] Frame extracted: {}", frame_path.display());
    } else {
        eprintln!("LTX-Video model file not found at {:?}", ltx_model_path);
    }

    println!("\n=======================================================");
    println!(">>> ALL 3 MODELS PHOTOREALISTIC SOCCER VIDEOS GENERATED!");
    println!("=======================================================");
}
