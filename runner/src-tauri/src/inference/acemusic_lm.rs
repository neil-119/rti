//! Pure-Rust Candle implementation of ACE Music V1 Flash's Looped Qwen3.5-2B LM.
//!
//! Architecture:
//! - 24 physical Qwen3.5-2B layers (`3x linear_attention : 1x full_attention`)
//! - Looped layout `[8 prelude, 8*depth core, 8 coda]` (default `depth=2` -> 32 logical visits)
//! - Orthogonal state injection (`orthoinj`) at core entry using `lm/loop/weights.safetensors`
//! - Stage 1 (Plan `<think>...</think>`) + Stage 2 (25 Hz music tokens `<|00000|>..<|32767|>`)
//!   with restricted music-token LM head scoring (8.5x faster matmul).
//!
//! Strictly `.safetensors`-only, zero Python.

use std::path::Path;

use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
use tokenizers::Tokenizer;

use super::acemusic_qwen35::{
    build_partial_rope_cos_sin, softplus_f32, Qwen35Config, Qwen35Layer, Qwen35LayerCache,
    Qwen35RmsNorm,
};
use super::ming_tts::DeterministicRng;
use super::safetensors_loader::SafeTensorsFile;

pub const MUSIC_TOKEN_RATE_HZ: usize = 25;
pub const MUSIC_TOKEN_VOCAB: usize = 32_768;
const CORE_START: usize = 8;
const CORE_END: usize = 16;
const LOOP_CONTEXT_MAX: usize = 24_576;

struct LoopParams {
    projection: Tensor, // [2048, 2048]
    scale: Tensor,      // [2048]
    decay: Tensor,      // [2048]
    initial: Tensor,    // [LOOP_CONTEXT_MAX, 2048]
    ortho_eps: f64,
    depth: usize,
}

impl LoopParams {
    fn load(loop_dir: &Path, hidden_size: usize, device: &Device, dtype: DType) -> Result<Self> {
        let st = SafeTensorsFile::open(&loop_dir.join("weights.safetensors"))
            .map_err(|e| candle_core::Error::Msg(format!("Failed to open loop weights: {e}")))?;
        let projection = st.load_tensor("projection.weight", device, dtype)?;
        let dt_bias = st.load_tensor("dt_bias", device, DType::F32)?;
        let log_a = st.load_tensor("log_a", device, DType::F32)?;

        let step = softplus_f32(&dt_bias)?;
        let scale = step.to_dtype(dtype)?;
        let decay = (&step * &log_a.exp()?)?.neg()?.exp()?.to_dtype(dtype)?;

        let init_path = loop_dir.join("initial_state.safetensors");
        let initial = if init_path.is_file() {
            let ist = SafeTensorsFile::open(&init_path)
                .map_err(|e| candle_core::Error::Msg(format!("Failed to open initial_state: {e}")))?;
            ist.load_tensor("initial_state", device, dtype)?
        } else {
            // Deterministic normal(0, 1/sqrt(hidden_size)) seeded with 42
            let mut rng = DeterministicRng::new(42);
            let inv_sqrt = 1.0f32 / (hidden_size as f32).sqrt();
            let vals: Vec<f32> = rng
                .randn_vec(LOOP_CONTEXT_MAX * hidden_size)
                .into_iter()
                .map(|v| v * inv_sqrt)
                .collect();
            Tensor::from_vec(vals, (LOOP_CONTEXT_MAX, hidden_size), device)?.to_dtype(dtype)?
        };

        Ok(Self {
            projection,
            scale,
            decay,
            initial,
            ortho_eps: 1e-6,
            depth: 2,
        })
    }

    fn inject(&self, state: &Tensor, write: &Tensor) -> Result<Tensor> {
        let retained = state.broadcast_mul(&self.decay)?;
        let orig_dtype = retained.dtype();
        let val = retained.to_dtype(DType::F32)?;
        let anchor = write.to_dtype(DType::F32)?;
        let num = (&val * &anchor)?.sum_keepdim(D::Minus1)?;
        let den = (anchor.sqr()?.sum_keepdim(D::Minus1)? + self.ortho_eps)?;
        let coeff = num.broadcast_div(&den)?;
        let ortho = (val - coeff.broadcast_mul(&anchor)?)?.to_dtype(orig_dtype)?;
        ortho + write
    }
}

pub struct AceMusicFlashLm {
    tokenizer: Tokenizer,
    embed_tokens: Tensor,
    /// Pre-sliced `[32768 + 1, 2048]` music-only + EOS LM head for 8.5x faster music decoding
    music_head: Tensor,
    music_token_offset: u32,
    eos_token_id: u32,
    im_end_token_id: u32,
    think_end_token_id: u32,
    layers: Vec<Qwen35Layer>,
    norm: Qwen35RmsNorm,
    loop_params: LoopParams,
    cfg: Qwen35Config,
    device: Device,
    dtype: DType,
}

impl AceMusicFlashLm {
    pub fn load(lm_dir: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let tok_path = lm_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| candle_core::Error::Msg(format!("Failed to load LM tokenizer: {e}")))?;

        let music_token_offset = tokenizer
            .token_to_id("<|00000|>")
            .ok_or_else(|| candle_core::Error::Msg("LM tokenizer missing <|00000|> token".into()))?;
        let eos_token_id = tokenizer.token_to_id("<|endoftext|>").unwrap_or(248044);
        let im_end_token_id = tokenizer.token_to_id("<|im_end|>").unwrap_or(248046);
        let think_end_token_id = tokenizer.token_to_id("</think>").unwrap_or(248069);

        let st = SafeTensorsFile::open(&lm_dir.join("model.safetensors"))
            .map_err(|e| candle_core::Error::Msg(format!("Failed to open LM safetensors: {e}")))?;

        let cfg = Qwen35Config::lm_2b();
        let embed_tokens = st.load_tensor("model.language_model.embed_tokens.weight", device, dtype)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Qwen35Layer::load(
                &st,
                &format!("model.language_model.layers.{i}"),
                i,
                &cfg,
                false,
                device,
                dtype,
            )?);
        }
        let norm = Qwen35RmsNorm::load(
            &st,
            "model.language_model.norm.weight",
            cfg.rms_norm_eps,
            device,
        )?;
        let loop_params = LoopParams::load(&lm_dir.join("loop"), cfg.hidden_size, device, dtype)?;

        // Slice music-only rows + <|im_end|> so music token decoding scores 32,769 rows instead of 280,845
        let music_rows = embed_tokens.narrow(0, music_token_offset as usize, MUSIC_TOKEN_VOCAB)?;
        let stop_row = embed_tokens.narrow(0, im_end_token_id as usize, 1)?;
        let music_head = Tensor::cat(&[&music_rows, &stop_row], 0)?.contiguous()?;

        Ok(Self {
            tokenizer,
            embed_tokens,
            music_head,
            music_token_offset,
            eos_token_id,
            im_end_token_id,
            think_end_token_id,
            layers,
            norm,
            loop_params,
            cfg,
            device: device.clone(),
            dtype,
        })
    }

    fn forward_step(
        &self,
        input_ids: &[u32],
        offset: usize,
        caches: &mut [Option<Qwen35LayerCache>],
    ) -> Result<Tensor> {
        let len = input_ids.len();
        let ids_t = Tensor::from_vec(input_ids.to_vec(), (len,), &self.device)?;
        let mut hidden = self.embed_tokens.index_select(&ids_t, 0)?.unsqueeze(0)?;

        let (cos, sin) = build_partial_rope_cos_sin(
            len,
            offset,
            self.cfg.rotary_dim(),
            self.cfg.rope_theta,
            &self.device,
            self.dtype,
        )?;

        let mut cache_idx = 0usize;
        // Prelude: layers 0..8
        for i in 0..CORE_START {
            hidden = self.layers[i].forward_causal(&hidden, &cos, &sin, Some(&mut caches[cache_idx]))?;
            cache_idx += 1;
        }

        // Core: layers 8..16 repeated `depth` times with orthoinj loop boundary
        let write = hidden
            .matmul(&self.loop_params.projection.transpose(0, 1)?.unsqueeze(0)?)?
            .broadcast_mul(&self.loop_params.scale)?;
        for visit in 0..self.loop_params.depth {
            let state = if visit == 0 {
                let start = offset.min(LOOP_CONTEXT_MAX.saturating_sub(len));
                self.loop_params.initial.narrow(0, start, len)?.unsqueeze(0)?
            } else {
                hidden.clone()
            };
            hidden = self.loop_params.inject(&state, &write)?;
            for i in CORE_START..CORE_END {
                hidden =
                    self.layers[i].forward_causal(&hidden, &cos, &sin, Some(&mut caches[cache_idx]))?;
                cache_idx += 1;
            }
        }

        // Coda: layers 16..24
        for i in CORE_END..self.cfg.num_hidden_layers {
            hidden = self.layers[i].forward_causal(&hidden, &cos, &sin, Some(&mut caches[cache_idx]))?;
            cache_idx += 1;
        }

        let normed = self.norm.forward(&hidden)?;
        // Return last-token hidden state [1, hidden_size]
        normed.i((0, len - 1, ..))?.unsqueeze(0)
    }

    /// Generate `duration_seconds * 25` raw music token codes (`0..32767`) for the DiT.
    pub fn generate_music_tokens<F>(
        &self,
        caption: &str,
        lyrics: &str,
        duration_seconds: f64,
        bpm: Option<u32>,
        keyscale: Option<&str>,
        timesignature: Option<&str>,
        seed: u64,
        mut on_progress: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(usize, usize),
    {
        let target_tokens = ((duration_seconds.clamp(5.0, 600.0)) * MUSIC_TOKEN_RATE_HZ as f64).floor() as usize;
        let norm_lyrics = if lyrics.trim().is_empty() {
            "[Instrumental]"
        } else {
            lyrics.trim()
        };

        // Construct exact Flash chat prompt + explicit CoT plan matching upstream stages.py:
        // PLAN_FIELDS = ("bpm", "caption", "duration", "keyscale", "language", "timesignature")
        let user_prompt = format!(
            "# Caption\n{}\n\n# Lyric\n{}\n\n\n# Reference\nnone\nuse_abc: false",
            caption.trim(),
            norm_lyrics
        );
        let mut cot_lines = Vec::new();
        if let Some(b) = bpm {
            cot_lines.push(format!("bpm: {b}"));
        }
        cot_lines.push(format!("caption: {}", caption.trim()));
        cot_lines.push(format!("duration: {}", duration_seconds.ceil() as u64));
        if let Some(ks) = keyscale {
            if !ks.trim().is_empty() {
                cot_lines.push(format!("keyscale: {}", ks.trim()));
            }
        }
        if norm_lyrics == "[Instrumental]" {
            cot_lines.push("language: zxx".to_string());
        }
        if let Some(ts) = timesignature {
            if !ts.trim().is_empty() {
                let ts_clean = ts.split('/').next().unwrap_or(ts).trim();
                cot_lines.push(format!("timesignature: {ts_clean}"));
            }
        }

        let full_prefix = format!(
            "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n{}\n</think>\n\n",
            user_prompt,
            cot_lines.join("\n")
        );

        let enc = self
            .tokenizer
            .encode(full_prefix.as_str(), false)
            .map_err(|e| candle_core::Error::Msg(format!("LM tokenize failed: {e}")))?;
        let prompt_ids: Vec<u32> = enc.get_ids().to_vec();

        let num_logical_layers = CORE_START
            + (CORE_END - CORE_START) * self.loop_params.depth
            + (self.cfg.num_hidden_layers - CORE_END);
        let mut caches: Vec<Option<Qwen35LayerCache>> = vec![None; num_logical_layers];

        // Prefill prompt + CoT plan in one forward pass
        let mut last_h = self.forward_step(&prompt_ids, 0, &mut caches)?;
        let mut offset = prompt_ids.len();

        let mut rng = DeterministicRng::new(seed);
        let mut codes: Vec<u32> = Vec::with_capacity(target_tokens);
        // Upstream Flash SAMPLING_DEFAULTS["music"]:
        // temperature=1.0, top_k=100, top_p=0.95, penalty=1.2, window=50
        let temperature = 1.0f32;
        let top_k = 100usize;
        let top_p = 0.95f32;
        let rep_penalty = 1.2f32;
        let rep_window = 50usize;

        for step in 0..target_tokens {
            if step % 25 == 0 || step + 1 == target_tokens {
                on_progress(step + 1, target_tokens);
            }
            // Fast restricted LM head: [1, 2048] @ [2048, 32769]
            let mut logits = last_h
                .matmul(&self.music_head.transpose(0, 1)?)?
                .squeeze(0)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;

            // Frequency-powered window repetition penalty matching upstream lm_window_penalty.py
            if rep_window > 0 && rep_penalty > 1.0 && !codes.is_empty() {
                let win_start = codes.len().saturating_sub(rep_window);
                let mut counts: std::collections::HashMap<usize, i32> = std::collections::HashMap::new();
                for &c in &codes[win_start..] {
                    *counts.entry(c as usize).or_insert(0) += 1;
                }
                for (tok, count) in counts {
                    if tok < logits.len() {
                        let factor = rep_penalty.powi(count);
                        if logits[tok] < 0.0 {
                            logits[tok] *= factor;
                        } else {
                            logits[tok] /= factor;
                        }
                    }
                }
            }

            // Sample from music tokens 0..32768 (allow stop only after 85% of requested duration)
            let allow_stop = step >= (target_tokens * 85) / 100;
            let sample_len = if allow_stop {
                MUSIC_TOKEN_VOCAB + 1
            } else {
                MUSIC_TOKEN_VOCAB
            };
            let picked = sample_top_k_top_p(&logits[..sample_len], temperature, top_k, top_p, &mut rng);
            if picked == MUSIC_TOKEN_VOCAB {
                break;
            }
            codes.push(picked as u32);

            let next_tok_id = self.music_token_offset + (picked as u32);
            if step + 1 < target_tokens {
                last_h = self.forward_step(&[next_tok_id], offset, &mut caches)?;
                offset += 1;
            }
        }

        let _ = (self.eos_token_id, self.im_end_token_id, self.think_end_token_id);
        Ok(codes)
    }
}

fn sample_top_k_top_p(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut DeterministicRng,
) -> usize {
    let inv_t = 1.0 / temperature.max(1e-4);
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let p = if v.is_finite() {
                ((v - max_v) * inv_t).exp()
            } else {
                0.0
            };
            (i, p)
        })
        .collect();

    // Sort descending and apply top_k truncation (upstream default top_k=100)
    indexed.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    indexed.truncate(top_k.max(1));

    let total: f32 = indexed.iter().map(|(_, p)| *p).sum();
    if total <= 0.0 || !total.is_finite() {
        return indexed.first().map(|(i, _)| *i).unwrap_or(0);
    }

    let mut cum = 0.0f32;
    let mut cut = indexed.len();
    for (idx, &(_, p)) in indexed.iter().enumerate() {
        cum += p / total;
        if cum >= top_p {
            cut = idx + 1;
            break;
        }
    }
    let slice = &indexed[..cut];
    let slice_sum: f32 = slice.iter().map(|(_, p)| *p).sum();
    let u = rng.next_f32_uniform() * slice_sum;
    let mut acc = 0.0f32;
    for &(tok, p) in slice {
        acc += p;
        if acc >= u {
            return tok;
        }
    }
    slice.last().map(|(i, _)| *i).unwrap_or(0)
}
