//! Unit test for BigVGAN v2 Audio VAE Decoder in Pure Rust & Candle on CUDA.

use std::path::Path;
use candle_core::{Device, Tensor};
use rti_runner::inference::minimax_audio_vae::BigVGANAudioDecoder;

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_audio_vae_cuda_decode() {
    let vae_path = Path::new("c:/repos/rti/models/minimax-h3/minimax_h3_audio_vae_fp32.safetensors");
    if !vae_path.exists() {
        eprintln!("Audio VAE weights not found at {:?}, skipping test", vae_path);
        return;
    }

    let dev = Device::new_cuda(0).unwrap_or(Device::Cpu);
    println!("Testing Audio VAE on {:?}", dev);

    let decoder = BigVGANAudioDecoder::load(vae_path, &dev).expect("Failed to load BigVGAN Audio VAE");

    // 1 second of audio latents: T = 40, channels = 32, stereo = 2
    let dummy_latents = Tensor::randn(0.0f32, 1.0f32, (1, 32, 2, 40), &dev).expect("Failed to create dummy latents");

    let pcm = decoder.decode(&dummy_latents).expect("Failed to decode audio latents");

    let expected_samples_per_channel = 40 * 800; // 32,000 samples
    let expected_total_stereo_samples = expected_samples_per_channel * 2; // 64,000 samples

    assert_eq!(pcm.len(), expected_total_stereo_samples);
    println!("Successfully decoded {} stereo PCM samples! (Duration: {:.2}s)", pcm.len() / 2, (pcm.len() / 2) as f64 / 32000.0);

    // Verify samples are bounded
    for &sample in &pcm {
        assert!(sample >= -1.0 && sample <= 1.0, "Sample out of bounds: {}", sample);
    }
}
