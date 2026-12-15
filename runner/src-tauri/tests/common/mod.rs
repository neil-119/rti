use std::collections::HashMap;
use std::path::Path;

use rti_runner::inference::ming_tts::{
    Ming3TtsConfig, AUDIO_FREQ_BINS, AUDIO_HEAD_OUT_DIM, AUDIO_HOP_LENGTH, AUDIO_N_FFT,
};
use safetensors::tensor::{serialize, Dtype as SafeDtype, TensorView};

/// Serializes synthetic Ming-3.0-tts-0.5B test weights in SafeTensors format for integration tests.
pub fn create_test_safetensors(
    path: &Path,
    cfg: &Ming3TtsConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut raw_buffers: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();

    fn add_raw(
        raw_buffers: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: Vec<usize>,
        val: f32,
    ) {
        let count: usize = shape.iter().product();
        let bytes: Vec<u8> = vec![val; count].iter().flat_map(|f| f.to_le_bytes()).collect();
        raw_buffers.push((name.to_string(), shape, bytes));
    }

    fn add_fn(
        raw_buffers: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: Vec<usize>,
        f: &dyn Fn(usize) -> f32,
    ) {
        let count: usize = shape.iter().product();
        let bytes: Vec<u8> = (0..count).map(f).flat_map(|v| v.to_le_bytes()).collect();
        raw_buffers.push((name.to_string(), shape, bytes));
    }

    // 1. LLM Backbone (model.model.*)
    add_fn(
        &mut raw_buffers,
        "model.model.embed_tokens.weight",
        vec![cfg.vocab_size, cfg.hidden_size],
        &|idx| ((idx as f32 * 0.13).sin()) * 0.02,
    );
    let head_dim = cfg.hidden_size / cfg.num_attention_heads;
    for i in 0..cfg.num_hidden_layers {
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.input_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.self_attn.q_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.self_attn.q_proj.bias", i), vec![cfg.hidden_size], 0.0);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.self_attn.k_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.self_attn.k_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.self_attn.v_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.self_attn.v_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.self_attn.o_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.post_attention_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.mlp.gate_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.mlp.up_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.mlp.down_proj.weight", i), vec![cfg.hidden_size, cfg.intermediate_size], 0.01);
    }
    add_raw(&mut raw_buffers, "model.model.norm.weight", vec![cfg.hidden_size], 1.0);

    // 2. Stop & Speaker Heads
    add_raw(&mut raw_buffers, "stop_head.weight", vec![2, cfg.hidden_size], 0.0);
    add_fn(&mut raw_buffers, "stop_head.bias", vec![2], &|idx| if idx == 0 { 2.0 } else { -2.0 });
    add_raw(&mut raw_buffers, "spk_head.weight", vec![cfg.hidden_size, 192], 0.01);
    add_raw(&mut raw_buffers, "spk_head.bias", vec![cfg.hidden_size], 0.0);

    // 3. Aggregator (linear_proj_audio.*)
    let agg_dim = cfg.aggregator_hidden_size;
    add_raw(&mut raw_buffers, "linear_proj_audio.word_embedder.weight", vec![1, agg_dim], 0.01);
    add_raw(&mut raw_buffers, "linear_proj_audio.x_embedder.weight", vec![agg_dim, cfg.acoustic_latent_dim], 0.01);
    add_raw(&mut raw_buffers, "linear_proj_audio.x_embedder.bias", vec![agg_dim], 0.0);
    for i in 0..cfg.aggregator_num_layers {
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.norm1.weight", i), vec![agg_dim], 1.0);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_q.weight", i), vec![agg_dim, agg_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_q.bias", i), vec![agg_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_k.weight", i), vec![agg_dim, agg_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_k.bias", i), vec![agg_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_v.weight", i), vec![agg_dim, agg_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_v.bias", i), vec![agg_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_out.0.weight", i), vec![agg_dim, agg_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_out.0.bias", i), vec![agg_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.norm2.weight", i), vec![agg_dim], 1.0);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.mlp.ff.0.0.weight", i), vec![agg_dim * 4, agg_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.mlp.ff.0.0.bias", i), vec![agg_dim * 4], 0.0);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.mlp.ff.2.weight", i), vec![agg_dim, agg_dim * 4], 0.01);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.mlp.ff.2.bias", i), vec![agg_dim], 0.0);
    }
    add_raw(&mut raw_buffers, "linear_proj_audio.final_layer.norm_final.weight", vec![agg_dim], 1.0);
    add_raw(&mut raw_buffers, "linear_proj_audio.final_layer.linear.weight", vec![cfg.hidden_size, agg_dim], 0.01);
    add_raw(&mut raw_buffers, "linear_proj_audio.final_layer.linear.bias", vec![cfg.hidden_size], 0.0);

    // 4. Flow-Matching DiT (flowloss.cfm.model.*)
    let dit_dim = cfg.dit_hidden_size;
    add_raw(&mut raw_buffers, "flowloss.cfm.model.t_embedder.time_mlp.0.weight", vec![dit_dim, 256], 0.01);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.t_embedder.time_mlp.0.bias", vec![dit_dim], 0.0);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.t_embedder.time_mlp.2.weight", vec![dit_dim, dit_dim], 0.01);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.t_embedder.time_mlp.2.bias", vec![dit_dim], 0.0);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.x_embedder.weight", vec![dit_dim, cfg.acoustic_latent_dim], 0.01);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.x_embedder.bias", vec![dit_dim], 0.0);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.c_embedder.cond_embedder.weight", vec![dit_dim, cfg.hidden_size], 0.01);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.c_embedder.cond_embedder.bias", vec![dit_dim], 0.0);
    for i in 0..cfg.dit_num_layers {
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.norm1.weight", i), vec![dit_dim], 1.0);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_q.weight", i), vec![dit_dim, dit_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_q.bias", i), vec![dit_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_k.weight", i), vec![dit_dim, dit_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_k.bias", i), vec![dit_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_v.weight", i), vec![dit_dim, dit_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_v.bias", i), vec![dit_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_out.0.weight", i), vec![dit_dim, dit_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_out.0.bias", i), vec![dit_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.norm2.weight", i), vec![dit_dim], 1.0);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.mlp.ff.0.0.weight", i), vec![dit_dim * 4, dit_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.mlp.ff.0.0.bias", i), vec![dit_dim * 4], 0.0);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.mlp.ff.2.weight", i), vec![dit_dim, dit_dim * 4], 0.01);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.mlp.ff.2.bias", i), vec![dit_dim], 0.0);
    }
    add_raw(&mut raw_buffers, "flowloss.cfm.model.final_layer.norm_final.weight", vec![dit_dim], 1.0);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.final_layer.linear.weight", vec![cfg.acoustic_latent_dim, dit_dim], 0.01);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.final_layer.linear.bias", vec![cfg.acoustic_latent_dim], 0.0);

    // 5. Audio VAE Encoder (audio.encoder.*)
    add_raw(&mut raw_buffers, "audio.encoder.fc1.weight", vec![cfg.hidden_size, AUDIO_HOP_LENGTH], 0.001);
    add_raw(&mut raw_buffers, "audio.encoder.fc2.weight", vec![cfg.hidden_size, cfg.hidden_size], 0.01);
    add_raw(&mut raw_buffers, "audio.encoder.fc2.bias", vec![cfg.hidden_size], 0.0);
    for i in 0..cfg.num_hidden_layers {
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.input_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.self_attn.q_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.self_attn.q_proj.bias", i), vec![cfg.hidden_size], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.self_attn.k_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.self_attn.k_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.self_attn.v_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.self_attn.v_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.self_attn.o_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.post_attention_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.mlp.gate_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.mlp.up_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.mlp.down_proj.weight", i), vec![cfg.hidden_size, cfg.intermediate_size], 0.01);
    }
    add_raw(&mut raw_buffers, "audio.encoder.encoder.norm.weight", vec![cfg.hidden_size], 1.0);
    add_raw(&mut raw_buffers, "audio.encoder.cls_embed", vec![1, 1, cfg.hidden_size], 0.01);
    for i in 0..4.min(cfg.num_hidden_layers) {
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.input_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.self_attn.q_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.self_attn.q_proj.bias", i), vec![cfg.hidden_size], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.self_attn.k_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.self_attn.k_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.self_attn.v_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.self_attn.v_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.self_attn.o_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.post_attention_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.mlp.gate_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.mlp.up_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.mlp.down_proj.weight", i), vec![cfg.hidden_size, cfg.intermediate_size], 0.01);
    }
    add_raw(&mut raw_buffers, "audio.encoder.aggregator.norm.weight", vec![cfg.hidden_size], 1.0);
    add_raw(&mut raw_buffers, "audio.encoder.fc3.weight", vec![cfg.acoustic_latent_dim * 2, cfg.hidden_size], 0.01);
    add_raw(&mut raw_buffers, "audio.encoder.fc3.bias", vec![cfg.acoustic_latent_dim * 2], 0.0);

    // 6. Audio VAE Decoder (audio.decoder.*) with ISTFTHead
    add_raw(&mut raw_buffers, "audio.decoder.fc1.weight", vec![cfg.hidden_size, cfg.acoustic_latent_dim], 0.01);
    add_raw(&mut raw_buffers, "audio.decoder.fc1.bias", vec![cfg.hidden_size], 0.0);
    add_raw(&mut raw_buffers, "audio.decoder.decoder.embed_tokens.weight", vec![1, cfg.hidden_size], 0.01);
    for i in 0..cfg.num_hidden_layers {
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.input_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.self_attn.q_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.self_attn.q_proj.bias", i), vec![cfg.hidden_size], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.self_attn.k_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.self_attn.k_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.self_attn.v_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.self_attn.v_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.self_attn.o_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.post_attention_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.mlp.gate_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.mlp.up_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.mlp.down_proj.weight", i), vec![cfg.hidden_size, cfg.intermediate_size], 0.01);
    }
    add_raw(&mut raw_buffers, "audio.decoder.decoder.norm.weight", vec![cfg.hidden_size], 1.0);
    add_raw(&mut raw_buffers, "audio.decoder.head.out.weight", vec![AUDIO_HEAD_OUT_DIM, cfg.hidden_size], 0.001);
    add_fn(&mut raw_buffers, "audio.decoder.head.out.bias", vec![AUDIO_HEAD_OUT_DIM], &|idx| {
        if idx < AUDIO_FREQ_BINS {
            if idx == 14 || idx == 28 || idx == 42 {
                3.5
            } else {
                -6.0
            }
        } else {
            0.0
        }
    });
    add_fn(&mut raw_buffers, "audio.decoder.head.istft.window", vec![AUDIO_N_FFT], &|n| {
        0.5 * (1.0 - (2.0 * std::f32::consts::PI * (n as f32) / (AUDIO_N_FFT as f32)).cos())
    });

    let mut map: HashMap<String, TensorView<'_>> = HashMap::new();
    for (name, shape, bytes) in &raw_buffers {
        let view = TensorView::new(SafeDtype::F32, shape.clone(), bytes.as_slice())?;
        map.insert(name.clone(), view);
    }

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let data = serialize(&map, None)?;
    std::fs::write(path, data)?;
    Ok(())
}
