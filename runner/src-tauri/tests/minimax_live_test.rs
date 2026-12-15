use std::path::PathBuf;
use rti_runner::inference::minimax_h3::{MiniMaxH3Config, MiniMaxH3Pipeline};
use rti_runner::inference::GenerationRequest;
use rti_runner::model_store::ModelStore;

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_minimax_h3_live_quant_and_generation() {
    let repo_models = PathBuf::from("models");
    let target_models = if repo_models.exists() {
        repo_models
    } else {
        PathBuf::from("../../models")
    };

    if !target_models.join("minimax-h3").exists() {
        eprintln!("MiniMax H3 model directory not found at {:?}, skipping live test", target_models);
        return;
    }

    let store = ModelStore::new(target_models);
    let manifest = store
        .inspect_model("minimax-h3")
        .expect("Failed to inspect real MiniMax H3 quant");

    assert!(manifest.is_valid);
    assert_eq!(manifest.safetensor_files.len(), 1);
    assert!(manifest.total_bytes > 20_000_000_000); // 20.97 GB

    let repo_output = PathBuf::from("sample_output");
    let output_dir = if repo_output.exists() {
        repo_output
    } else {
        PathBuf::from("../../sample_output")
    };

    let pipeline = MiniMaxH3Pipeline::new_with_lock(
        MiniMaxH3Config::default(),
        manifest,
        candle_core::Device::Cpu,
        false, // unlocked for this authorized test
    )
    .expect("Failed to initialize pipeline");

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

    let result = pipeline
        .generate_to_file(&req, &output_dir)
        .expect("Failed to generate clip");

    let generated_file = output_dir.join(&result.asset_filename);
    assert!(generated_file.exists());
    assert!(std::fs::metadata(&generated_file).unwrap().len() > 0);

    let canonical_sample = output_dir.join("minimax_h3_dystopian_kid_vs_shadow_demons.mp4");
    let _ = std::fs::copy(&generated_file, &canonical_sample);

    println!(
        "SUCCESS: Validated 20.97 GB quant header and generated sample clip: {}",
        canonical_sample.display()
    );
}
