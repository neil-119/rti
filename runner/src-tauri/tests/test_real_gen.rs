use std::path::PathBuf;
use candle_core::Device;
use rti_runner::inference::minimax_h3::{MiniMaxH3Config, MiniMaxH3Pipeline};
use rti_runner::inference::GenerationRequest;
use rti_runner::model_store::ModelManifest;

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_real_minimax_h3_generation() {
    let model_path = PathBuf::from(r"C:\repos\rti\models\minimax-h3\minimax_h3_fl2va_pruned_int8_convrot.safetensors");
    if !model_path.exists() {
        eprintln!("Model not found at {:?}", model_path);
        return;
    }

    let out_dir = PathBuf::from(r"C:\repos\rti\sample_output");
    std::fs::create_dir_all(&out_dir).unwrap();

    let manifest = ModelManifest {
        model_id: "minimax-h3".into(),
        directory: model_path.parent().unwrap().to_path_buf(),
        safetensor_files: vec![model_path],
        total_bytes: 0,
        available_quants: vec![],
        active_quant: Some("int8".to_string()),
        is_valid: true,
    };

    let mut pipeline = MiniMaxH3Pipeline::new_with_lock(
        MiniMaxH3Config::default(),
        manifest,
        Device::Cpu,
        true,
    )
    .expect("initialize MiniMaxH3Pipeline");
    pipeline.unlock();

    let req = GenerationRequest {
        prompt: "an apocalyptic dystopian world and a lone kid is fighting shadow demons".into(),
        negative_prompt: None,
        seed: Some(42),
        num_frames: Some(24),
        width: Some(640),
        height: Some(360),
        steps: Some(4),
        guidance_scale: Some(7.5),
        ..Default::default()
    };

    let res = pipeline
        .generate_to_file(&req, &out_dir)
        .expect("generate_to_file succeeded");

    let generated_path = out_dir.join(&res.asset_filename);
    let out_file = out_dir.join("minimax_h3_dystopian_kid_vs_shadow_demons.mp4");
    std::fs::copy(&generated_path, &out_file).expect("copy to canonical sample output");
    if generated_path != out_file {
        let _ = std::fs::remove_file(&generated_path);
    }

    let file_meta = std::fs::metadata(&out_file).expect("output metadata");
    println!(
        "SUCCESS! Generated real video file: {} ({} bytes)",
        out_file.display(),
        file_meta.len()
    );
    assert!(file_meta.len() > 1000);
}
