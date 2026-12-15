//! Pure-Rust Candle implementation of `Qwen3-Embedding-0.6B` for ACE-Step 1.5
//! (`ACE-Step/Ace-Step1.5/Qwen3-Embedding-0.6B/model.safetensors`).
//!
//! Zero Python dependencies. Strictly loads weights from `.safetensors` files.
//! Matches `acestep/core/generation/handler/conditioning_embed.py`:
//! - Caption/Metas prompt -> full 28-layer causal Qwen3 `last_hidden_state` (`[1, L_text, 1024]`)
//! - Lyrics prompt -> RAW `embed_tokens` lookup ONLY (`[1, L_lyric, 1024]`)

use std::path::Path;

use candle_core::{DType, Device, Module, Result as CandleResult, Tensor};
use candle_nn::{embedding, linear_no_bias, rms_norm, Embedding, Linear, RmsNorm, VarBuilder};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

pub const DEFAULT_DIT_INSTRUCTION: &str = "Fill the audio semantic mask based on the given conditions:";
pub const ACESTEP_ENDOFTEXT_TOKEN_ID: u32 = 151_643;
pub const ACESTEP_TEXT_MAX_LEN: usize = 256;
pub const ACESTEP_LYRIC_MAX_LEN: usize = 2048;

/// Configuration for `Qwen3-Embedding-0.6B` (parsed from `Qwen3-Embedding-0.6B/config.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AceStepQwenConfig {
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
}

fn default_vocab_size() -> usize {
    151_669
}
fn default_hidden_size() -> usize {
    1024
}
fn default_intermediate_size() -> usize {
    3072
}
fn default_num_hidden_layers() -> usize {
    28
}
fn default_num_attention_heads() -> usize {
    16
}
fn default_num_key_value_heads() -> usize {
    8
}
fn default_head_dim() -> usize {
    128
}
fn default_rms_norm_eps() -> f64 {
    1e-6
}
fn default_rope_theta() -> f64 {
    1_000_000.0
}

impl Default for AceStepQwenConfig {
    fn default() -> Self {
        Self {
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: default_num_key_value_heads(),
            head_dim: default_head_dim(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
        }
    }
}

impl AceStepQwenConfig {
    #[cfg(test)]
    pub fn test_config() -> Self {
        Self {
            vocab_size: 256,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16, // Deliberately != hidden_size / num_heads (just like real Qwen3-0.6B!)
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
        }
    }
}

/// Precomputed Qwen3 half-split RoPE tables (`cos`, `sin`) of shape `[1, 1, seq_len, head_dim / 2]`.
pub struct Qwen3RopeCache {
    pub cos: Tensor,
    pub sin: Tensor,
}

impl Qwen3RopeCache {
    pub fn build(seq_len: usize, head_dim: usize, rope_theta: f64, dtype: DType, device: &Device) -> CandleResult<Self> {
        let half = head_dim / 2;
        let mut cos_vec = Vec::with_capacity(seq_len * half);
        let mut sin_vec = Vec::with_capacity(seq_len * half);
        let inv_freqs: Vec<f64> = (0..half)
            .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / head_dim as f64))
            .collect();

        for pos in 0..seq_len {
            let p = pos as f64;
            for &inv_f in &inv_freqs {
                let angle = p * inv_f;
                cos_vec.push(angle.cos() as f32);
                sin_vec.push(angle.sin() as f32);
            }
        }
        let cos = Tensor::from_vec(cos_vec, (1, 1, seq_len, half), device)?.to_dtype(dtype)?;
        let sin = Tensor::from_vec(sin_vec, (1, 1, seq_len, half), device)?.to_dtype(dtype)?;
        Ok(Self { cos, sin })
    }

    /// Applies HuggingFace Qwen3 half-split RoPE to `x` of shape `[B, H, S, head_dim]`.
    pub fn apply(&self, x: &Tensor) -> CandleResult<Tensor> {
        let head_dim = x.dim(3)?;
        let half = head_dim / 2;
        let x1 = x.narrow(3, 0, half)?;
        let x2 = x.narrow(3, half, half)?;
        let r1 = (x1.broadcast_mul(&self.cos)? - x2.broadcast_mul(&self.sin)?)?;
        let r2 = (x1.broadcast_mul(&self.sin)? + x2.broadcast_mul(&self.cos)?)?;
        Tensor::cat(&[&r1, &r2], 3)
    }
}

/// Repeats KV heads `[B, H_kv, S, D]` -> `[B, H_q, S, D]` for GQA fallback attention.
pub fn repeat_kv(x: &Tensor, n_rep: usize) -> CandleResult<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, h_kv, s, d) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, h_kv, n_rep, s, d))?
        .reshape((b, h_kv * n_rep, s, d))
}

struct Qwen3SelfAttn {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl Qwen3SelfAttn {
    fn load(cfg: &AceStepQwenConfig, vb: VarBuilder) -> CandleResult<Self> {
        let q_out = cfg.num_attention_heads * cfg.head_dim;
        let kv_out = cfg.num_key_value_heads * cfg.head_dim;
        Ok(Self {
            q_proj: linear_no_bias(cfg.hidden_size, q_out, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(cfg.hidden_size, kv_out, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(cfg.hidden_size, kv_out, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(q_out, cfg.hidden_size, vb.pp("o_proj"))?,
            q_norm: rms_norm(cfg.head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: rms_norm(cfg.head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        rope: &Qwen3RopeCache,
        causal_mask: Option<&Tensor>,
        use_flash_attn: bool,
    ) -> CandleResult<Tensor> {
        let (b, s, _) = x.dims3()?;
        let q = self
            .q_norm
            .forward(&self.q_proj.forward(x)?.reshape((b, s, self.num_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_norm
            .forward(&self.k_proj.forward(x)?.reshape((b, s, self.num_kv_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = rope.apply(&q)?;
        let k = rope.apply(&k)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();

        #[cfg(feature = "flash-attn")]
        if use_flash_attn
            && q.device().is_cuda()
            && matches!(q.dtype(), DType::BF16 | DType::F16)
            && self.head_dim <= 256
            && self.head_dim % 8 == 0
        {
            let q_fa = q.transpose(1, 2)?.contiguous()?;
            let k_fa = k.transpose(1, 2)?.contiguous()?;
            let v_fa = v.transpose(1, 2)?.contiguous()?;
            let out_fa = candle_flash_attn::flash_attn(&q_fa, &k_fa, &v_fa, scale as f32, true)?;
            let out = out_fa.reshape((b, s, self.num_heads * self.head_dim))?;
            return self.o_proj.forward(&out);
        }
        let _ = use_flash_attn;

        let n_rep = self.num_heads / self.num_kv_heads;
        let k_rep = repeat_kv(&k, n_rep)?;
        let v_rep = repeat_kv(&v, n_rep)?;

        let in_dtype = q.dtype();
        let q_f32 = q.to_dtype(DType::F32)?;
        let k_f32 = k_rep.to_dtype(DType::F32)?;
        let v_f32 = v_rep.to_dtype(DType::F32)?;

        let mut scores = (q_f32.matmul(&k_f32.transpose(2, 3)?)? * scale)?;
        if let Some(mask) = causal_mask {
            scores = scores.broadcast_add(mask)?;
        }
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let out = probs
            .matmul(&v_f32)?
            .to_dtype(in_dtype)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&out)
    }
}

struct Qwen3Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Qwen3Mlp {
    fn load(hidden: usize, inter: usize, vb: VarBuilder) -> CandleResult<Self> {
        Ok(Self {
            gate_proj: linear_no_bias(hidden, inter, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(hidden, inter, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(inter, hidden, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let gate = candle_nn::ops::silu(&self.gate_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        self.down_proj.forward(&(gate * up)?)
    }
}

struct Qwen3Layer {
    input_layernorm: RmsNorm,
    self_attn: Qwen3SelfAttn,
    post_attention_layernorm: RmsNorm,
    mlp: Qwen3Mlp,
}

impl Qwen3Layer {
    fn load(cfg: &AceStepQwenConfig, vb: VarBuilder) -> CandleResult<Self> {
        Ok(Self {
            input_layernorm: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            self_attn: Qwen3SelfAttn::load(cfg, vb.pp("self_attn"))?,
            post_attention_layernorm: rms_norm(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp: Qwen3Mlp::load(cfg.hidden_size, cfg.intermediate_size, vb.pp("mlp"))?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        rope: &Qwen3RopeCache,
        causal_mask: Option<&Tensor>,
        use_flash_attn: bool,
    ) -> CandleResult<Tensor> {
        let residual = x;
        let h = self.input_layernorm.forward(x)?;
        let attn_out = self.self_attn.forward(&h, rope, causal_mask, use_flash_attn)?;
        let x = (residual + attn_out)?;
        let residual2 = &x;
        let h2 = self.post_attention_layernorm.forward(&x)?;
        let mlp_out = self.mlp.forward(&h2)?;
        residual2 + mlp_out
    }
}

/// Complete Pure-Rust `Qwen3-Embedding-0.6B` model for ACE-Step 1.5 conditioning.
pub struct AceStepQwenTextEncoder {
    pub config: AceStepQwenConfig,
    pub embed_tokens: Embedding,
    layers: Vec<Qwen3Layer>,
    norm: RmsNorm,
    pub device: Device,
    pub dtype: DType,
    pub use_flash_attn: bool,
}

impl AceStepQwenTextEncoder {
    pub fn load(config: AceStepQwenConfig, vb: VarBuilder, use_flash_attn: bool) -> CandleResult<Self> {
        let device = vb.device().clone();
        let dtype = vb.dtype();
        let embed_tokens = embedding(config.vocab_size, config.hidden_size, vb.pp("embed_tokens"))?;
        let layers_vb = vb.pp("layers");
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(Qwen3Layer::load(&config, layers_vb.pp(i))?);
        }
        let norm = rms_norm(config.hidden_size, config.rms_norm_eps, vb.pp("norm"))?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            device,
            dtype,
            use_flash_attn,
        })
    }

    pub fn from_safetensors(
        path: &Path,
        config: AceStepQwenConfig,
        device: &Device,
        dtype: DType,
        use_flash_attn: bool,
    ) -> CandleResult<Self> {
        crate::model_store::ModelStore::validate_safetensors_extension(path)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        // SAFETY: Validated read-only `.safetensors` file mmap'd for immutable tensor reads.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, device)? };
        Self::load(config, vb, use_flash_attn)
    }

    /// Full 28-layer causal forward pass (`text_encoder(input_ids).last_hidden_state`).
    /// Used for the SFT Caption + Metas prompt (`[1, L_text, 1024]`).
    pub fn encode_text_hidden_states(&self, token_ids: &[u32]) -> CandleResult<Tensor> {
        let seq_len = token_ids.len().max(1);
        let ids_vec = if token_ids.is_empty() {
            vec![ACESTEP_ENDOFTEXT_TOKEN_ID]
        } else {
            token_ids.to_vec()
        };
        let ids = Tensor::from_vec(ids_vec, (1, seq_len), &self.device)?;
        let mut h = self.embed_tokens.forward(&ids)?;

        let rope = Qwen3RopeCache::build(
            seq_len,
            self.config.head_dim,
            self.config.rope_theta,
            self.dtype,
            &self.device,
        )?;

        let needs_mask = !self.use_flash_attn
            || !self.device.is_cuda()
            || !matches!(self.dtype, DType::BF16 | DType::F16);
        let causal_mask = if needs_mask && seq_len > 1 {
            Some(build_causal_mask_f32(seq_len, &self.device)?)
        } else {
            None
        };

        for layer in &self.layers {
            h = layer.forward(&h, &rope, causal_mask.as_ref(), self.use_flash_attn)?;
        }
        self.norm.forward(&h)
    }

    /// Raw embedding-table lookup ONLY (`text_encoder.embed_tokens(lyric_token_ids)`).
    /// Upstream ACE-Step passes raw token embeddings (NOT the 28-layer hidden states)
    /// into `encoder.lyric_encoder` (`[1, L_lyric, 1024]`).
    pub fn encode_lyric_embeddings(&self, token_ids: &[u32]) -> CandleResult<Tensor> {
        let seq_len = token_ids.len().max(1);
        let ids_vec = if token_ids.is_empty() {
            vec![ACESTEP_ENDOFTEXT_TOKEN_ID]
        } else {
            token_ids.to_vec()
        };
        let ids = Tensor::from_vec(ids_vec, (1, seq_len), &self.device)?;
        self.embed_tokens.forward(&ids)
    }
}

fn build_causal_mask_f32(seq_len: usize, device: &Device) -> CandleResult<Tensor> {
    let mut data = vec![0.0f32; seq_len * seq_len];
    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            data[i * seq_len + j] = f32::NEG_INFINITY;
        }
    }
    Tensor::from_vec(data, (1, 1, seq_len, seq_len), device)
}

/// Formats the exact ACE-Step 1.5 SFT caption + metadata prompt matching `constants.py` and `metadata_utils.py`.
pub fn format_sft_caption_prompt(
    instruction: Option<&str>,
    caption: &str,
    bpm: Option<u32>,
    timesignature: Option<&str>,
    keyscale: Option<&str>,
    duration_sec: f64,
) -> String {
    let raw_inst = instruction
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_DIT_INSTRUCTION);
    let inst = if raw_inst.ends_with(':') {
        raw_inst.to_string()
    } else {
        format!("{}:", raw_inst)
    };

    let bpm_str = match bpm {
        Some(v) if (30..=300).contains(&v) => v.to_string(),
        _ => "N/A".to_string(),
    };
    let ts_str = timesignature
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "N/A")
        .unwrap_or("N/A");
    let key_str = keyscale
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "N/A")
        .unwrap_or("N/A");
    let dur_int = duration_sec.round().clamp(10.0, 600.0) as u32;

    let metas = format!(
        "- bpm: {}\n- timesignature: {}\n- keyscale: {}\n- duration: {} seconds\n",
        bpm_str, ts_str, key_str, dur_int
    );
    format!(
        "# Instruction\n{}\n\n# Caption\n{}\n\n# Metas\n{}<|endoftext|>\n",
        inst,
        caption.trim(),
        metas
    )
}

/// Formats the exact ACE-Step 1.5 lyric encoder prompt matching `prompt_utils.py:_format_lyrics`.
pub fn format_lyrics_prompt(lyrics: Option<&str>, vocal_language: Option<&str>) -> String {
    let clean_lyrics = lyrics
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("[Instrumental]");
    let is_instrumental = clean_lyrics.eq_ignore_ascii_case("[Instrumental]");
    let lang = vocal_language
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(if is_instrumental { "unknown" } else { "en" });
    format!("# Languages\n{}\n\n# Lyric\n{}<|endoftext|>", lang, clean_lyrics)
}

/// Tokenizes text using `Qwen3-Embedding-0.6B/tokenizer.json`, truncating to `max_len` tokens
/// while preserving special tokens such as `<|endoftext|>` (ID `151643`).
pub fn tokenize_acestep_prompt(
    tokenizer: &Tokenizer,
    text: &str,
    max_len: usize,
) -> Result<Vec<u32>, String> {
    let encoding = tokenizer
        .encode(text, false)
        .map_err(|e| format!("ACE-Step tokenizer error: {}", e))?;
    let mut ids = encoding.get_ids().to_vec();
    if ids.len() > max_len {
        ids.truncate(max_len);
    }
    if ids.is_empty() {
        ids.push(ACESTEP_ENDOFTEXT_TOKEN_ID);
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn test_sft_prompt_and_lyric_formatting_matches_upstream() {
        let cap = format_sft_caption_prompt(
            None,
            "Eerie dark cosmic orchestral film score with deep sub-bass drone and mournful cello",
            Some(68),
            Some("4"),
            Some("D minor"),
            225.0,
        );
        let expected_cap = "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\nEerie dark cosmic orchestral film score with deep sub-bass drone and mournful cello\n\n# Metas\n- bpm: 68\n- timesignature: 4\n- keyscale: D minor\n- duration: 225 seconds\n<|endoftext|>\n";
        assert_eq!(cap, expected_cap);

        let lyr_inst = format_lyrics_prompt(None, None);
        assert_eq!(lyr_inst, "# Languages\nunknown\n\n# Lyric\n[Instrumental]<|endoftext|>");

        let lyr_vox = format_lyrics_prompt(Some("[Verse 1]\nDrifting into night"), Some("en"));
        assert_eq!(
            lyr_vox,
            "# Languages\nen\n\n# Lyric\n[Verse 1]\nDrifting into night<|endoftext|>"
        );
    }

    #[test]
    fn test_qwen3_embedding_forward_vs_raw_lyric_lookup() {
        let dev = Device::Cpu;
        let cfg = AceStepQwenConfig::test_config();
        let mut map = HashMap::new();

        // Populate distinct embedding rows so raw lookup differs clearly from transformer output
        let mut emb_data = vec![0.0f32; cfg.vocab_size * cfg.hidden_size];
        for r in 0..cfg.vocab_size {
            for c in 0..cfg.hidden_size {
                emb_data[r * cfg.hidden_size + c] = ((r * 7 + c * 3) % 19) as f32 * 0.05 - 0.45;
            }
        }
        map.insert(
            "embed_tokens.weight".to_string(),
            Tensor::from_vec(emb_data, (cfg.vocab_size, cfg.hidden_size), &dev).unwrap(),
        );
        let q_out = cfg.num_attention_heads * cfg.head_dim;
        let kv_out = cfg.num_key_value_heads * cfg.head_dim;
        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{}", i);
            map.insert(format!("{}.input_layernorm.weight", p), Tensor::ones(cfg.hidden_size, DType::F32, &dev).unwrap());
            map.insert(format!("{}.post_attention_layernorm.weight", p), Tensor::ones(cfg.hidden_size, DType::F32, &dev).unwrap());
            map.insert(format!("{}.self_attn.q_proj.weight", p), (Tensor::ones((q_out, cfg.hidden_size), DType::F32, &dev).unwrap() * 0.02).unwrap());
            map.insert(format!("{}.self_attn.k_proj.weight", p), (Tensor::ones((kv_out, cfg.hidden_size), DType::F32, &dev).unwrap() * 0.02).unwrap());
            map.insert(format!("{}.self_attn.v_proj.weight", p), (Tensor::ones((kv_out, cfg.hidden_size), DType::F32, &dev).unwrap() * 0.02).unwrap());
            map.insert(format!("{}.self_attn.o_proj.weight", p), (Tensor::ones((cfg.hidden_size, q_out), DType::F32, &dev).unwrap() * 0.02).unwrap());
            map.insert(format!("{}.self_attn.q_norm.weight", p), Tensor::ones(cfg.head_dim, DType::F32, &dev).unwrap());
            map.insert(format!("{}.self_attn.k_norm.weight", p), Tensor::ones(cfg.head_dim, DType::F32, &dev).unwrap());
            map.insert(format!("{}.mlp.gate_proj.weight", p), (Tensor::ones((cfg.intermediate_size, cfg.hidden_size), DType::F32, &dev).unwrap() * 0.02).unwrap());
            map.insert(format!("{}.mlp.up_proj.weight", p), (Tensor::ones((cfg.intermediate_size, cfg.hidden_size), DType::F32, &dev).unwrap() * 0.02).unwrap());
            map.insert(format!("{}.mlp.down_proj.weight", p), (Tensor::ones((cfg.hidden_size, cfg.intermediate_size), DType::F32, &dev).unwrap() * 0.02).unwrap());
        }
        map.insert("norm.weight".to_string(), Tensor::ones(cfg.hidden_size, DType::F32, &dev).unwrap());

        let vb = VarBuilder::from_tensors(map, DType::F32, &dev);
        let enc = AceStepQwenTextEncoder::load(cfg.clone(), vb, false).unwrap();

        let ids = [3u32, 11, 27, 42];
        let text_hs = enc.encode_text_hidden_states(&ids).unwrap();
        let lyric_emb = enc.encode_lyric_embeddings(&ids).unwrap();

        assert_eq!(text_hs.dims3().unwrap(), (1, 4, cfg.hidden_size));
        assert_eq!(lyric_emb.dims3().unwrap(), (1, 4, cfg.hidden_size));

        // Full transformer output must differ from raw embed_tokens lookup
        let diff = (text_hs - lyric_emb).unwrap().abs().unwrap().mean_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(diff > 1e-3, "expected full causal forward to differ from raw embedding lookup");
    }

    #[test]
    fn test_real_acestep_tokenizer_encodes_endoftext_if_present() {
        let Some(tok_path) = crate::model_store::ModelStore::resolve_model_dir_candidates("ace-step-1.5")
            .into_iter()
            .map(|d| d.join("tokenizer.json"))
            .find(|p| p.is_file())
        else {
            return;
        };
        let tokenizer = Tokenizer::from_file(tok_path).expect("load real ACE-Step tokenizer.json");
        let lyr = format_lyrics_prompt(None, None);
        let ids = tokenize_acestep_prompt(&tokenizer, &lyr, ACESTEP_LYRIC_MAX_LEN).unwrap();
        assert_eq!(
            ids.last().copied(),
            Some(ACESTEP_ENDOFTEXT_TOKEN_ID),
            "expected <|endoftext|> to encode as 151643, got {:?}",
            ids
        );
    }
}
