use std::path::PathBuf;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;
use candle_core::{Device, Tensor, DType};

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_benchmark_block_forward() {
    let path = PathBuf::from(r"C:\repos\rti\models\minimax-h3\minimax_h3_fl2va_pruned_int8_convrot.safetensors");
    let mut file = File::open(&path).expect("open file");
    
    let mut hl_buf = [0u8; 8];
    file.read_exact(&mut hl_buf).unwrap();
    let hl = u64::from_le_bytes(hl_buf);
    
    let mut header_buf = vec![0u8; hl as usize];
    file.read_exact(&mut header_buf).unwrap();
    let header: serde_json::Value = serde_json::from_slice(&header_buf).unwrap();
    
    let dev = Device::Cpu;
    println!("Testing memory & compute for DiT patch projection & forward pass...");
    
    // Test video_patch_proj
    let vp_w_info = &header["video_patch_proj.weight"];
    let vp_start = 8 + hl + vp_w_info["data_offsets"][0].as_u64().unwrap();
    let vp_len = (vp_w_info["data_offsets"][1].as_u64().unwrap() - vp_w_info["data_offsets"][0].as_u64().unwrap()) as usize;
    file.seek(SeekFrom::Start(vp_start)).unwrap();
    let mut vp_bytes = vec![0u8; vp_len];
    file.read_exact(&mut vp_bytes).unwrap();
    
    let vp_f32: Vec<f32> = vp_bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let vp_weight = Tensor::from_vec(vp_f32, (5376, 96), &dev).unwrap();
    
    // Latents: say 16 frames, 8x8 patches = 64 tokens * 16 = 1024 tokens of dim 96
    let seq_len = 256;
    let latents = Tensor::randn(0.0f32, 1.0f32, (seq_len, 96), &dev).unwrap();
    
    let t0 = Instant::now();
    let projected = latents.matmul(&vp_weight.t().unwrap()).unwrap();
    println!("Patch projection for {} tokens to dim 5376 took {:?}", seq_len, t0.elapsed());
    assert_eq!(projected.shape().dims(), &[seq_len, 5376]);
    
    // Now let's benchmark 1 INT8 linear layer: say qkv_proj
    let qkv_info = &header["blocks.0.attn.qkv_proj.weight"];
    let qkv_start = 8 + hl + qkv_info["data_offsets"][0].as_u64().unwrap();
    let qkv_len = (qkv_info["data_offsets"][1].as_u64().unwrap() - qkv_info["data_offsets"][0].as_u64().unwrap()) as usize;
    file.seek(SeekFrom::Start(qkv_start)).unwrap();
    
    // Only read a subset or row for benchmark
    println!("qkv weight total bytes: {} MB", qkv_len / (1024 * 1024));
}
