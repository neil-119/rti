use std::path::PathBuf;
use rti_runner::inference::safetensors_loader::SafeTensorsFile;

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_inspect_wan_models() {
    let base = PathBuf::from(r"c:\repos\rti\models\wan-2.1");
    let dit_path = base.join("wan2.1_t2v_1.3B_fp16.safetensors");
    let vae_path = base.join("wan_2.1_vae.safetensors");
    let t5_path = base.join("umt5_xxl_fp8_e4m3fn_scaled.safetensors");

    println!("=== Inspecting Wan 2.1 DiT ===");
    if let Ok(dit_sf) = SafeTensorsFile::open(&dit_path) {
        let mut names = dit_sf.tensor_names();
        names.sort();
        println!("DiT total tensors: {}", names.len());
        for name in names.iter().take(40) {
            let shape = dit_sf.tensor_shape(name).unwrap_or_default();
            println!("  {} -> {:?}", name, shape);
        }
        for name in names.iter().skip(names.len().saturating_sub(15)) {
            let shape = dit_sf.tensor_shape(name).unwrap_or_default();
            println!("  {} -> {:?}", name, shape);
        }
    } else {
        println!("Failed to open DiT");
    }

    println!("=== Inspecting Wan 2.1 VAE ===");
    if let Ok(vae_sf) = SafeTensorsFile::open(&vae_path) {
        let mut names = vae_sf.tensor_names();
        names.sort();
        println!("VAE total tensors: {}", names.len());
        for name in names.iter() {
            if name.starts_with("decoder") || name.starts_with("conv") {
                let shape = vae_sf.tensor_shape(name).unwrap_or_default();
                println!("  VAE: {} -> {:?}", name, shape);
            }
        }
    }

    println!("=== Inspecting UMT5 XXL FP8 ===");
    match SafeTensorsFile::open(&t5_path) {
        Ok(t5_sf) => {
            let mut names = t5_sf.tensor_names();
            names.sort();
            println!("UMT5 total tensors: {}", names.len());
            for name in names.iter().take(20) {
                let shape = t5_sf.tensor_shape(name).unwrap_or_default();
                println!("  UMT5: {} -> {:?}", name, shape);
            }
        }
        Err(e) => {
            println!("Failed to open UMT5: {:?}", e);
        }
    }

    println!("=== Testing Pure Rust SentencePiece Parser ===");
    let sp_path = base.join("spiece.model");
    let bytes = std::fs::read(&sp_path).unwrap();
    let mut offset = 0;
    let mut pieces = Vec::new();

    fn read_varint(data: &[u8], offset: &mut usize) -> u64 {
        let mut result = 0u64;
        let mut shift = 0;
        while *offset < data.len() {
            let byte = data[*offset];
            *offset += 1;
            result |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        result
    }

    while offset < bytes.len() {
        let tag = read_varint(&bytes, &mut offset);
        if tag == 0 {
            break;
        }
        let field_num = tag >> 3;
        let wire_type = tag & 0x7;
        if field_num == 1 && wire_type == 2 {
            let len = read_varint(&bytes, &mut offset) as usize;
            let end = (offset + len).min(bytes.len());
            let sub_data = &bytes[offset..end];
            offset = end;

            // Parse SentencePiece
            let mut sub_offset = 0;
            let mut piece_str = String::new();
            let mut piece_score = 0.0f32;
            let mut piece_type = 1u64; // default NORMAL

            while sub_offset < sub_data.len() {
                let s_tag = read_varint(sub_data, &mut sub_offset);
                let s_field = s_tag >> 3;
                let s_wire = s_tag & 0x7;
                match (s_field, s_wire) {
                    (1, 2) => {
                        let s_len = read_varint(sub_data, &mut sub_offset) as usize;
                        let s_end = (sub_offset + s_len).min(sub_data.len());
                        piece_str = String::from_utf8_lossy(&sub_data[sub_offset..s_end]).to_string();
                        sub_offset = s_end;
                    }
                    (2, 5) => {
                        if sub_offset + 4 <= sub_data.len() {
                            let mut buf = [0u8; 4];
                            buf.copy_from_slice(&sub_data[sub_offset..sub_offset + 4]);
                            piece_score = f32::from_le_bytes(buf);
                            sub_offset += 4;
                        }
                    }
                    (3, 0) => {
                        piece_type = read_varint(sub_data, &mut sub_offset);
                    }
                    (_, 0) => {
                        read_varint(sub_data, &mut sub_offset);
                    }
                    (_, 2) => {
                        let s_len = read_varint(sub_data, &mut sub_offset) as usize;
                        sub_offset = (sub_offset + s_len).min(sub_data.len());
                    }
                    (_, 5) => {
                        sub_offset += 4;
                    }
                    _ => break,
                }
            }
            pieces.push((piece_str, piece_score, piece_type));
        } else {
            // Other top level fields in ModelProto (e.g. TrainerSpec, NormalizerSpec)
            match wire_type {
                0 => { read_varint(&bytes, &mut offset); }
                2 => {
                    let len = read_varint(&bytes, &mut offset) as usize;
                    offset = (offset + len).min(bytes.len());
                }
                5 => { offset += 4; }
                _ => break,
            }
        }
    }

    println!("Successfully parsed {} SentencePiece tokens from spiece.model!", pieces.len());
    for (i, p) in pieces.iter().take(15).enumerate() {
        println!("  Token #{}: {:?} (score: {}, type: {})", i, p.0, p.1, p.2);
    }
    for (i, p) in pieces.iter().skip(pieces.len().saturating_sub(5)).enumerate() {
        println!("  Token #{}: {:?} (score: {}, type: {})", pieces.len() - 5 + i, p.0, p.1, p.2);
    }
    if let Ok(t5_sf) = SafeTensorsFile::open(&t5_path) {
        let mut names = t5_sf.tensor_names();
        names.sort();
        println!("UMT5 total tensors: {}", names.len());
        let q_name = "encoder.block.0.layer.0.SelfAttention.q.weight";
        let q_scale = "encoder.block.0.layer.0.SelfAttention.q.scale_weight";
        println!("  q.weight shape: {:?}", t5_sf.tensor_shape(q_name));
        println!("  q.scale_weight shape: {:?}", t5_sf.tensor_shape(q_scale));
        fn fp8_e4m3fn_to_f32(byte: u8) -> f32 {
            let sign = (byte >> 7) & 1;
            let exp = (byte >> 3) & 0x0f;
            let mant = byte & 0x07;
            let sign_mult = if sign == 1 { -1.0f32 } else { 1.0f32 };

            if exp == 0 {
                // Subnormal
                sign_mult * (2.0f32).powi(-6) * (mant as f32 / 8.0)
            } else if exp == 15 && mant == 7 {
                // NaN in E4M3FN (0x7F and 0xFF)
                f32::NAN
            } else {
                // Normal
                sign_mult * (2.0f32).powi(exp as i32 - 7) * (1.0 + mant as f32 / 8.0)
            }
        }

        let mut lut = [0.0f32; 256];
        for b in 0..=255u8 {
            lut[b as usize] = fp8_e4m3fn_to_f32(b);
        }

        println!("FP8 E4M3FN sample values:");
        println!("  0x00 -> {}", lut[0]);
        println!("  0x01 (min subnormal) -> {}", lut[1]);
        println!("  0x08 (min normal, exp=1) -> {}", lut[8]);
        println!("  0x38 (exp=7, 1.0) -> {}", lut[0x38]);
        let dev = candle_core::Device::Cpu;
        let t = t5_sf.load_tensor(q_name, &dev, candle_core::DType::F32);
        println!("load_tensor q.weight (FP8 E4M3 dequantized to F32): {:?}", t.map(|x| (x.shape().clone(), x.dtype())));
        let embed = "shared.weight";
        println!("  shared.weight shape: {:?}", t5_sf.tensor_shape(embed));
        let final_norm = "encoder.final_layer_norm.weight";
        println!("  final_layer_norm shape: {:?}", t5_sf.tensor_shape(final_norm));
    }

    println!("=== Checking VAE head.2.bias ===");
    let dev = candle_core::Device::Cpu;
    let vae_sf = SafeTensorsFile::open(&vae_path).unwrap();
    let head_b = vae_sf.load_tensor("decoder.head.2.bias", &dev, candle_core::DType::F32).unwrap();
    println!("decoder.head.2.bias: {:?}", head_b.to_vec1::<f32>().unwrap());
    let vae_sf = SafeTensorsFile::open(&vae_path).unwrap();
    for k in vae_sf.tensor_names() {
        if !k.starts_with("decoder.") {
            println!("  {} -> {:?}", k, vae_sf.tensor_shape(&k));
        }
    }
    let dit_sf = SafeTensorsFile::open(&dit_path).unwrap();
    let mut b0_keys: Vec<String> = dit_sf.tensor_names().into_iter().filter(|k| k.starts_with("model.diffusion_model.blocks.0.")).collect();
    b0_keys.sort();
    for k in b0_keys {
        println!("  {} -> {:?}", k, dit_sf.tensor_shape(&k));
    }
    let mut dit_special: Vec<String> = dit_sf.tensor_names().into_iter().filter(|k| {
        k.contains("time_") || k.contains("modulation") || k.contains("rope") || k.contains("freq") || k.contains("head")
    }).collect();
    dit_special.sort();
    for k in dit_special {
        println!("  {} -> {:?}", k, dit_sf.tensor_shape(&k));
    }
}
