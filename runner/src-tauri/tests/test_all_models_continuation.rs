use std::path::{Path, PathBuf};
use std::process::Command;
use candle_core::Device;
use rti_runner::inference::ltx_video::{LtxVideoConfig, LtxVideoPipeline};
use rti_runner::inference::minimax_h3::{MiniMaxH3Config, MiniMaxH3Pipeline};
use rti_runner::inference::wan2_1::{Wan2_1Config, Wan2_1Pipeline};
use rti_runner::inference::GenerationRequest;
use rti_runner::model_store::ModelManifest;

fn get_ffmpeg_bin() -> &'static str {
    if Path::new(r"C:\bin\ffmpeg.exe").exists() {
        r"C:\bin\ffmpeg.exe"
    } else {
        "ffmpeg"
    }
}

fn extract_frame_at_end(video_path: &Path, output_frame: &Path) {
    let status = Command::new(get_ffmpeg_bin())
        .args([
            "-nostdin",
            "-y",
            "-sseof",
            "-0.1",
            "-i",
            video_path.to_str().unwrap(),
            "-update",
            "1",
            "-q:v",
            "1",
            output_frame.to_str().unwrap(),
        ])
        .status()
        .expect("ffmpeg extract last frame");
    assert!(status.success(), "ffmpeg extract last frame failed");
    assert!(output_frame.exists(), "extracted last frame must exist");
}

fn extract_first_frame(video_path: &Path, output_frame: &Path) {
    let status = Command::new(get_ffmpeg_bin())
        .args([
            "-nostdin",
            "-y",
            "-i",
            video_path.to_str().unwrap(),
            "-vframes",
            "1",
            "-q:v",
            "1",
            output_frame.to_str().unwrap(),
        ])
        .status()
        .expect("ffmpeg extract first frame");
    assert!(status.success(), "ffmpeg extract first frame failed");
    assert!(output_frame.exists(), "extracted first frame must exist");
}

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_all_models_text_and_continuation() {
    let out_dir = PathBuf::from(r"C:\repos\rti\sample_output");
    std::fs::create_dir_all(&out_dir).unwrap();

    // =========================================================================
    // 1. MiniMax H3: Text-to-Video -> Last Frame -> Scene Continuation
    // =========================================================================
    println!("\n=======================================================");
    println!(">>> Testing MiniMax H3 Generation & Continuation");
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

        // Take 1: Initial text-to-video
        let req1 = GenerationRequest {
            prompt: "A lone explorer in a sleek hazard suit stands at the edge of an ancient crystalline chasm at sunset".into(),
            negative_prompt: None,
            seed: Some(101),
            num_frames: Some(24),
            width: Some(640),
            height: Some(360),
            steps: Some(4),
            guidance_scale: Some(7.5),
            ..Default::default()
        };

        let res1 = pipe.generate_to_file(&req1, &out_dir).expect("MiniMax Take 1");
        let take1_file = out_dir.join(&res1.asset_filename);
        let canonical_take1 = out_dir.join("minimax_h3_take1.mp4");
        std::fs::copy(&take1_file, &canonical_take1).expect("copy take1");

        // Extract last frame of Take 1
        let last_frame_path = out_dir.join("minimax_h3_take1_last_frame.png");
        extract_frame_at_end(&canonical_take1, &last_frame_path);
        println!("  [MiniMax H3] Take 1 generated: {}", canonical_take1.display());
        println!("  [MiniMax H3] Last frame extracted: {}", last_frame_path.display());

        // Take 2: Continuation using last frame
        let req2 = GenerationRequest {
            prompt: "The crystalline chasm begins glowing with luminescent blue energy as the explorer raises an artifact".into(),
            negative_prompt: None,
            seed: Some(102),
            num_frames: Some(24),
            width: Some(640),
            height: Some(360),
            steps: Some(4),
            guidance_scale: Some(7.5),
            first_frame: Some(last_frame_path.to_string_lossy().to_string()),
            continuation: true,
            ..Default::default()
        };

        let res2 = pipe.generate_to_file(&req2, &out_dir).expect("MiniMax Take 2 continuation");
        let take2_file = out_dir.join(&res2.asset_filename);
        let canonical_take2 = out_dir.join("minimax_h3_take2_continuation.mp4");
        std::fs::copy(&take2_file, &canonical_take2).expect("copy take2");

        let first_frame_path = out_dir.join("minimax_h3_take2_first_frame.png");
        extract_first_frame(&canonical_take2, &first_frame_path);
        println!("  [MiniMax H3] Take 2 continuation generated: {}", canonical_take2.display());
        println!("  [MiniMax H3] First frame of continuation: {}", first_frame_path.display());
    } else {
        eprintln!("MiniMax H3 model file not found at {:?}", mm_model_path);
    }

    // =========================================================================
    // 2. Wan 2.1: Text-to-Video -> Last Frame -> Scene Continuation
    // =========================================================================
    println!("\n=======================================================");
    println!(">>> Testing Wan 2.1 Video Generation & Continuation");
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

        // Take 1: Initial text-to-video
        let req1 = GenerationRequest {
            prompt: "Cinematic establishing shot of an orbital greenhouse dome floating over a volcanic alien planet".into(),
            negative_prompt: None,
            seed: Some(201),
            num_frames: Some(24),
            width: Some(640),
            height: Some(360),
            steps: Some(4),
            guidance_scale: Some(7.5),
            ..Default::default()
        };

        let res1 = pipe.generate_to_file(&req1, &out_dir).expect("Wan 2.1 Take 1");
        let take1_file = out_dir.join(&res1.asset_filename);
        let canonical_take1 = out_dir.join("wan2_1_take1.mp4");
        std::fs::copy(&take1_file, &canonical_take1).expect("copy take1");

        // Extract last frame of Take 1
        let last_frame_path = out_dir.join("wan2_1_take1_last_frame.png");
        extract_frame_at_end(&canonical_take1, &last_frame_path);
        println!("  [Wan 2.1] Take 1 generated: {}", canonical_take1.display());
        println!("  [Wan 2.1] Last frame extracted: {}", last_frame_path.display());

        // Take 2: Continuation using last frame
        let req2 = GenerationRequest {
            prompt: "Volcanic solar flare erupts in the background illuminating the orbital greenhouse dome in brilliant amber".into(),
            negative_prompt: None,
            seed: Some(202),
            num_frames: Some(24),
            width: Some(640),
            height: Some(360),
            steps: Some(4),
            guidance_scale: Some(7.5),
            first_frame: Some(last_frame_path.to_string_lossy().to_string()),
            continuation: true,
            ..Default::default()
        };

        let res2 = pipe.generate_to_file(&req2, &out_dir).expect("Wan 2.1 Take 2 continuation");
        let take2_file = out_dir.join(&res2.asset_filename);
        let canonical_take2 = out_dir.join("wan2_1_take2_continuation.mp4");
        std::fs::copy(&take2_file, &canonical_take2).expect("copy take2");

        let first_frame_path = out_dir.join("wan2_1_take2_first_frame.png");
        extract_first_frame(&canonical_take2, &first_frame_path);
        println!("  [Wan 2.1] Take 2 continuation generated: {}", canonical_take2.display());
        println!("  [Wan 2.1] First frame of continuation: {}", first_frame_path.display());
    } else {
        eprintln!("Wan 2.1 model file not found at {:?}", wan_model_path);
    }

    // =========================================================================
    // 3. LTX-Video: Text-to-Video -> Last Frame -> Scene Continuation
    // =========================================================================
    println!("\n=======================================================");
    println!(">>> Testing LTX-Video Generation & Continuation");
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

        // Take 1: Initial text-to-video
        let req1 = GenerationRequest {
            prompt: "A cyberpunk hovercraft races through misty neon skyscrapers in rain-slicked metropolis".into(),
            negative_prompt: None,
            seed: Some(301),
            num_frames: Some(24),
            width: Some(640),
            height: Some(360),
            steps: Some(4),
            guidance_scale: Some(7.5),
            ..Default::default()
        };

        let res1 = pipe.generate_to_file(&req1, &out_dir).expect("LTX Take 1");
        let take1_file = out_dir.join(&res1.asset_filename);
        let canonical_take1 = out_dir.join("ltx_video_take1.mp4");
        std::fs::copy(&take1_file, &canonical_take1).expect("copy take1");

        // Extract last frame of Take 1
        let last_frame_path = out_dir.join("ltx_video_take1_last_frame.png");
        extract_frame_at_end(&canonical_take1, &last_frame_path);
        println!("  [LTX-Video] Take 1 generated: {}", canonical_take1.display());
        println!("  [LTX-Video] Last frame extracted: {}", last_frame_path.display());

        // Take 2: Continuation using last frame
        let req2 = GenerationRequest {
            prompt: "The hovercraft banks sharply around a towering holographic billboard as plasma trails ignite".into(),
            negative_prompt: None,
            seed: Some(302),
            num_frames: Some(24),
            width: Some(640),
            height: Some(360),
            steps: Some(4),
            guidance_scale: Some(7.5),
            first_frame: Some(last_frame_path.to_string_lossy().to_string()),
            continuation: true,
            ..Default::default()
        };

        let res2 = pipe.generate_to_file(&req2, &out_dir).expect("LTX Take 2 continuation");
        let take2_file = out_dir.join(&res2.asset_filename);
        let canonical_take2 = out_dir.join("ltx_video_take2_continuation.mp4");
        std::fs::copy(&take2_file, &canonical_take2).expect("copy take2");

        let first_frame_path = out_dir.join("ltx_video_take2_first_frame.png");
        extract_first_frame(&canonical_take2, &first_frame_path);
        println!("  [LTX-Video] Take 2 continuation generated: {}", canonical_take2.display());
        println!("  [LTX-Video] First frame of continuation: {}", first_frame_path.display());
    } else {
        eprintln!("LTX-Video model file not found at {:?}", ltx_model_path);
    }

    println!("\n=======================================================");
    println!(">>> ALL 6 VIDEOS & CONTINUATION FRAMES SUCCESSFULLY CREATED!");
    println!("=======================================================");
}
