use candle_core::{Device, Result, Tensor};
use rti_runner::inference::wan_vae::WanVaeDecoder;
use std::path::Path;

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_wan_vae_native_candle_decode() -> Result<()> {
    let path = Path::new(r"c:\repos\rti\models\wan-2.1\wan_2.1_vae.safetensors");
    if !path.exists() {
        println!("Wan 2.1 VAE weights not found at {:?}, skipping test", path);
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    let dev = Device::new_cuda(0).unwrap_or(Device::Cpu);
    #[cfg(not(feature = "cuda"))]
    let dev = Device::Cpu;
    println!("Loading Wan 2.1 3D Causal VAE strictly from .safetensors...");
    let decoder = WanVaeDecoder::load_from_safetensors(path, &dev)?;

    // Test with 1 latent frame: [1, 16, 1, 8, 8]
    let lat = Tensor::randn(0.0f32, 1.0f32, (1, 16, 1, 8, 8), &dev)?;
    let t0 = std::time::Instant::now();
    let video = decoder.decode(&lat)?;
    println!("Decoded in {:?}! Video output shape: {:?}", t0.elapsed(), video.shape());

    // 1 frame -> 4 frames (2x temporal upsampling at block 3, 2x at block 7)
    // 8x8 spatial -> 64x64 spatial (2x at block 3, 2x at block 7, 2x at block 11)
    assert_eq!(video.dims5()?, (1, 3, 4, 64, 64));

    let rgb_bytes = WanVaeDecoder::tensor_to_rgb24_bytes(&video)?;
    for c in 0..3 {
        let ch = video.get(0)?.get(c)?;
        let min = ch.flatten_all()?.min(0)?.to_vec0::<f32>()?;
        let max = ch.flatten_all()?.max(0)?.to_vec0::<f32>()?;
        let mean = ch.flatten_all()?.mean(0)?.to_vec0::<f32>()?;
        println!("  Channel {}: min={:.3}, max={:.3}, mean={:.3}", c, min, max, mean);
    }
    assert_eq!(rgb_bytes.len(), 4 * 64 * 64 * 3);
    println!("Successfully converted to {} raw RGB24 bytes!", rgb_bytes.len());
    Ok(())
}
