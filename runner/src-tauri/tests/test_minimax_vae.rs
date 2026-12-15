//! Verification test for pure Rust Candle MiniMax 3D ViT Video VAE on NVIDIA RTX 5090.

use std::path::PathBuf;
use candle_core::{DType, Device, Tensor};
use rti_runner::inference::minimax_vae::MiniMaxH3VideoVAE;

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_minimax_vae_cuda_decode() {
    let device = Device::new_cuda(0).expect("NVIDIA CUDA device required for RTX 5090 inference");
    let model_dir = PathBuf::from("C:\\repos\\rti\\models\\minimax-h3");
    let vae_path = model_dir.join("minimax_h3_video_vae_int8_convrot.safetensors");

    if !vae_path.exists() {
        eprintln!("MiniMax VAE weights not found at {:?}, skipping", vae_path);
        return;
    }

    let dtype = DType::BF16;
    let vae = MiniMaxH3VideoVAE::load(&vae_path, &device, dtype)
        .expect("Loading MiniMax Video VAE onto CUDA should succeed");

    println!("Testing VAE decode on CUDA...");
    let latents = Tensor::randn(0.0f32, 1.0f32, (1, 24, 5, 30, 44), &device)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();

    let video = vae.decode(&latents, &device).expect("VAE decode should succeed");
    assert_eq!(video.dims(), &[1, 3, 17, 480, 704]);
    println!("Decoded video dimensions: {:?}", video.dims());

    let video_f32 = video.to_dtype(DType::F32).unwrap();
    let min_val = video_f32.min_all().unwrap().to_scalar::<f32>().unwrap();
    let max_val = video_f32.max_all().unwrap().to_scalar::<f32>().unwrap();
    println!("Pixel value range: min={:.4}, max={:.4}", min_val, max_val);
    assert!(!min_val.is_nan() && !max_val.is_nan(), "Video pixels must not contain NaN");
}
