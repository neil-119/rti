//! Verification test for pure Rust Candle MiniMaxDiT on NVIDIA RTX 5090.

use std::path::PathBuf;
use candle_core::{DType, Device, Tensor};
use rti_runner::inference::minimax_dit::{patchify_video, unpatchify_video, MiniMaxDiT};

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_patchify_roundtrip() {
    let device = Device::Cpu;
    let b = 1;
    let c = 24;
    let t = 5;
    let h = 30;
    let w = 44;

    let latent = Tensor::randn(0.0f32, 1.0f32, (b, c, t, h, w), &device).unwrap();
    let patched = patchify_video(&latent).unwrap();
    assert_eq!(patched.dims(), &[t * (h / 2) * (w / 2), 96]);

    let reconstructed = unpatchify_video(&patched, t, h / 2, w / 2, c).unwrap();
    assert_eq!(reconstructed.dims(), &[b, c, t, h, w]);

    let diff = (&latent - &reconstructed).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
    println!("Patchify roundtrip max difference: {:.2e}", diff);
    assert!(diff < 1e-6, "Patchify/unpatchify roundtrip must be exact");
}

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_minimax_dit_cuda_step() {
    let device = Device::new_cuda(0).expect("NVIDIA CUDA device required for RTX 5090 inference");
    let model_dir = PathBuf::from("C:\\repos\\rti\\models\\minimax-h3");
    let dit_path = model_dir.join("minimax_h3_fl2va_pruned_int8_convrot.safetensors");

    if !dit_path.exists() {
        eprintln!("MiniMax DiT weights not found at {:?}, skipping", dit_path);
        return;
    }

    let dtype = DType::BF16;
    let dit = MiniMaxDiT::load(&dit_path, &device, dtype)
        .expect("Loading MiniMax DiT onto CUDA should succeed");

    // 1. Test text refiner
    println!("Testing TokenRefiner on CUDA...");
    let prompt_embed = Tensor::randn(0.0f32, 1.0f32, (1, 17, 5120), &device)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let refined_text = dit.refine_text(&prompt_embed).expect("Text refining should succeed");
    assert_eq!(refined_text.dims(), &[1, 17, 5376]);
    println!("Refined text shape: {:?}", refined_text.dims());

    // 2. Test 1 forward step
    println!("Testing DiT forward step on CUDA...");
    let video_latents = Tensor::randn(0.0f32, 1.0f32, (1, 24, 5, 30, 44), &device)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let audio_latents = Tensor::randn(0.0f32, 1.0f32, (1, 32, 2, 28), &device)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();

    let (v_video, v_audio) = dit.forward_step(&video_latents, &audio_latents, 1.0, &refined_text, &device)
        .expect("DiT forward step should succeed");
    assert_eq!(v_video.dims(), &[1, 24, 5, 30, 44]);
    assert_eq!(v_audio.dims(), &[1, 32, 2, 28]);
    println!("Output video velocity field shape: {:?}", v_video.dims());
    println!("Output audio velocity field shape: {:?}", v_audio.dims());

    let norm = v_video.to_dtype(DType::F32).unwrap().sqr().unwrap().sum_all().unwrap().sqrt().unwrap().to_scalar::<f32>().unwrap();
    let audio_norm = v_audio.to_dtype(DType::F32).unwrap().sqr().unwrap().sum_all().unwrap().sqrt().unwrap().to_scalar::<f32>().unwrap();
    println!("Output velocity field norms: video={:.4}, audio={:.4}", norm, audio_norm);
    assert!(!norm.is_nan() && !audio_norm.is_nan(), "Velocity fields must not contain NaN");
    assert!(!norm.is_infinite() && !audio_norm.is_infinite(), "Velocity fields must not contain Inf");
    assert!(norm > 0.0 && audio_norm > 0.0, "Velocity field norms must be non-zero");
}
