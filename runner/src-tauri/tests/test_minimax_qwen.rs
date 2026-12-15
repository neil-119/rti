//! Verification test for pure Rust Candle Qwen3-VL 32B Prompt Encoder on NVIDIA RTX 5090.

use std::path::PathBuf;
use candle_core::{DType, Device};
use rti_runner::inference::minimax_qwen::encode_prompt_qwen3vl;

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_qwen3vl_prompt_encoding_cuda() {
    let device = Device::new_cuda(0).expect("NVIDIA CUDA device required for RTX 5090 inference");
    let model_dir = PathBuf::from("C:\\repos\\rti\\models\\minimax-h3");
    let text_path = model_dir.join("qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
    let tok_path = model_dir.join("tokenizer");

    if !text_path.exists() || !tok_path.exists() {
        eprintln!("MiniMax Qwen3-VL weights or tokenizer not found at {:?}, skipping", model_dir);
        return;
    }

    let prompt = "a cinematic shot of a female soccer player running and kicking a soccer ball into the goal";
    let dtype = DType::BF16;

    let prompt_embed = encode_prompt_qwen3vl(prompt, &text_path, &tok_path, &device, dtype)
        .expect("Pure Rust Qwen3-VL prompt encoding should succeed");

    let dims = prompt_embed.dims();
    println!("Prompt embedding dimensions: {:?}", dims);
    assert_eq!(dims[0], 1, "Batch dimension must be 1");
    assert!(dims[1] > 0, "Sequence length must be > 0");
    assert_eq!(dims[2], 5120, "Hidden feature dimension must be 5120");

    let mean_val = prompt_embed.to_dtype(DType::F32).unwrap().mean_all().unwrap().to_scalar::<f32>().unwrap();
    println!("Prompt embedding mean: {:.4}", mean_val);
    assert!(!mean_val.is_nan(), "Prompt embedding must not contain NaN");
    assert!(!mean_val.is_infinite(), "Prompt embedding must not contain Inf");
}
