//! Pure-Rust Candle implementation of ACE Music V1 Flash's `FlowText2Music` DiT,
//! dual Qwen3.5-0.6B text/lyric encoders, and 16-NFE Adams-Bashforth (`ab3`)
//! streaming flow-matching sampler.
//!
//! Strictly `.safetensors`-only, zero Python.

use std::path::Path;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{ops, Linear};
use tokenizers::Tokenizer;

use super::acemusic_qwen35::{
    build_partial_rope_cos_sin, Qwen35Config, Qwen35Layer, Qwen35RmsNorm,
};
use super::ming_tts::DeterministicRng;
use super::safetensors_loader::SafeTensorsFile;

pub const WINDOW_FRAMES: usize = 768;
pub const WINDOW_OVERLAP: usize = 256;
pub const WINDOW_REDO: usize = 64;
pub const LATENT_DIM: usize = 128;

fn load_linear(
    st: &SafeTensorsFile,
    w_key: &str,
    b_key: Option<&str>,
    device: &Device,
    dtype: DType,
) -> Result<Linear> {
    let w = st.load_tensor(w_key, device, dtype)?;
    let b = match b_key {
        Some(k) => Some(st.load_tensor(k, device, dtype)?),
        None => None,
    };
    Ok(Linear::new(w, b))
}

/// Sinusoidal timestep embedding + 2-layer SiLU MLP (`256 -> 2048 -> 2048`).
#[derive(Debug, Clone)]
struct TimestepEmbedding {
    fc1: Linear,
    fc2: Linear,
    freqs: Tensor,
}

impl TimestepEmbedding {
    fn load(st: &SafeTensorsFile, prefix: &str, device: &Device, dtype: DType) -> Result<Self> {
        let fc1 = load_linear(
            st,
            &format!("{prefix}.mlp.0.weight"),
            Some(&format!("{prefix}.mlp.0.bias")),
            device,
            dtype,
        )?;
        let fc2 = load_linear(
            st,
            &format!("{prefix}.mlp.2.weight"),
            Some(&format!("{prefix}.mlp.2.bias")),
            device,
            dtype,
        )?;
        let half = 128usize;
        let ln_max = 10_000.0f32.ln();
        let mut f = Vec::with_capacity(half);
        for i in 0..half {
            f.push((-ln_max * (i as f32) / (half as f32)).exp());
        }
        let freqs = Tensor::from_vec(f, (1, half), device)?;
        Ok(Self { fc1, fc2, freqs })
    }

    fn forward(&self, t: f32, dtype: DType, device: &Device) -> Result<Tensor> {
        let t_t = Tensor::from_vec(vec![t], (1, 1), device)?;
        let args = t_t.broadcast_mul(&self.freqs)?; // [1, 128]
        let emb = Tensor::cat(&[&args.cos()?, &args.sin()?], D::Minus1)?.to_dtype(dtype)?;
        let h = ops::silu(&self.fc1.forward(&emb)?)?;
        self.fc2.forward(&h)?.unsqueeze(0) // [1, 1, 2048]
    }
}

/// Causal Qwen3.5-0.6B text encoder (`prompt_encoder` or `lyrics_encoder`) with host-resident
/// `embed_tokens` table (saving ~970 MiB VRAM across the two encoders).
#[derive(Debug, Clone)]
struct FlashTextEncoder {
    /// Kept on CPU host RAM (`[248320, 1024]`)
    embed_tokens_cpu: Tensor,
    layers: Vec<Qwen35Layer>,
    norm: Qwen35RmsNorm,
    cfg: Qwen35Config,
}

impl FlashTextEncoder {
    fn load(st: &SafeTensorsFile, prefix: &str, device: &Device, dtype: DType) -> Result<Self> {
        let cfg = Qwen35Config::text_0_6b();
        let embed_tokens_cpu = st.load_tensor(&format!("{prefix}.embed_tokens.weight"), &Device::Cpu, dtype)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Qwen35Layer::load(
                st,
                &format!("{prefix}.transformer.layers.{i}"),
                i,
                &cfg,
                false,
                device,
                dtype,
            )?);
        }
        let norm = Qwen35RmsNorm::load(st, &format!("{prefix}.norm.weight"), cfg.rms_norm_eps, device)?;
        Ok(Self {
            embed_tokens_cpu,
            layers,
            norm,
            cfg,
        })
    }

    fn encode(&self, token_ids: &[u32], device: &Device, dtype: DType) -> Result<Tensor> {
        let len = token_ids.len().max(1);
        let ids_cpu = Tensor::from_vec(token_ids.to_vec(), (len,), &Device::Cpu)?;
        let mut h = self
            .embed_tokens_cpu
            .index_select(&ids_cpu, 0)?
            .unsqueeze(0)?
            .to_device(device)?
            .to_dtype(dtype)?;
        let (cos, sin) = build_partial_rope_cos_sin(
            len,
            0,
            self.cfg.rotary_dim(),
            self.cfg.rope_theta,
            device,
            dtype,
        )?;
        for layer in &self.layers {
            h = layer.forward_causal(&h, &cos, &sin, None)?;
        }
        self.norm.forward(&h)
    }
}

/// Format caption & lyrics into the exact training strings expected by `prompt_encoder` and `lyrics_encoder`.
pub fn format_dit_condition(
    caption: &str,
    lyrics: &str,
    duration_seconds: f64,
    bpm: Option<u32>,
    timesignature: Option<&str>,
    keyscale: Option<&str>,
    vocal_language: Option<&str>,
) -> (String, String) {
    let bpm_str = bpm
        .map(|b| b.to_string())
        .unwrap_or_else(|| "N/A".to_string());
    let ts_str = timesignature
        .map(|s| s.replace("time signature", "").trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "N/A".to_string());
    let ks_str = keyscale
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "N/A".to_string());
    let dur_secs = duration_seconds.ceil() as u64;

    let prompt_text = format!(
        "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n{}\n\n# Metas\n- bpm: {}\n- timesignature: {}\n- keyscale: {}\n- duration: {} seconds\n<|endoftext|>\n",
        caption.trim(),
        bpm_str,
        ts_str,
        ks_str,
        dur_secs
    );

    let stripped_words: String = lyrics
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !(l.starts_with('[') && l.ends_with(']')))
        .collect::<Vec<_>>()
        .join(" ");
    let lang = if stripped_words.is_empty() {
        "zxx".to_string()
    } else {
        vocal_language
            .and_then(|s| s.split(',').next())
            .map(str::trim)
            .filter(|s| !s.is_empty() && !matches!(*s, "unknown" | "und" | "zxx" | "N/A" | "none"))
            .unwrap_or("en")
            .to_string()
    };
    let lyric_text = format!("# Languages\n{}\n\n# Lyric\n{}<|endoftext|>\n", lang, lyrics);
    (prompt_text, lyric_text)
}

/// Complete ACE Music V1 Flash DiT + Dual Text Encoders.
pub struct AceMusicFlashDiT {
    tokenizer: Tokenizer,
    prompt_encoder: FlashTextEncoder,
    lyrics_encoder: FlashTextEncoder,
    layers: Vec<Qwen35Layer>,
    final_norm: Qwen35RmsNorm,
    target_proj: Linear,
    src_proj: Linear,
    proj_in: Linear,
    proj_out: Linear,
    prompt_proj: Linear,
    lyric_proj: Linear,
    flow_head: Linear,
    t_embed: TimestepEmbedding,
    mask_embed: Tensor,
    time_embed: Tensor,
    music_token_embed: Tensor,
    music_token_proj: Linear,
    vocal_null_token: Tensor,
    silence_latents: Tensor,
    cfg: Qwen35Config,
    device: Device,
    dtype: DType,
}

impl AceMusicFlashDiT {
    pub fn load(dit_dir: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let weights_path = dit_dir.join("weights.safetensors");
        let tok_path = dit_dir.join("tokenizer").join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| candle_core::Error::Msg(format!("Failed to load DiT tokenizer: {e}")))?;
        let st = SafeTensorsFile::open(&weights_path)
            .map_err(|e| candle_core::Error::Msg(format!("Failed to open DiT safetensors: {e}")))?;

        let prompt_encoder = FlashTextEncoder::load(&st, "prompt_encoder", device, dtype)?;
        let lyrics_encoder = FlashTextEncoder::load(&st, "lyrics_encoder", device, dtype)?;

        let cfg = Qwen35Config::lm_2b();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Qwen35Layer::load(
                &st,
                &format!("model.transformer.layers.{i}"),
                i,
                &cfg,
                true,
                device,
                dtype,
            )?);
        }
        let final_norm = Qwen35RmsNorm::load(&st, "model.final_norm.weight", cfg.rms_norm_eps, device)?;

        let target_proj = load_linear(&st, "model.target_proj.weight", Some("model.target_proj.bias"), device, dtype)?;
        let src_proj = load_linear(&st, "model.src_proj.weight", Some("model.src_proj.bias"), device, dtype)?;

        // proj_in is Conv1d kernel=1: [2048, 8192, 1] -> squeeze(2) -> Linear(8192, 2048)
        let proj_in_w = st.load_tensor("model.proj_in.weight", device, dtype)?.squeeze(2)?;
        let proj_in_b = st.load_tensor("model.proj_in.bias", device, dtype)?;
        let proj_in = Linear::new(proj_in_w, Some(proj_in_b));

        // proj_out is ConvTranspose1d kernel=1: [2048, 2048, 1] -> squeeze(2).transpose(0,1)
        let proj_out_w = st
            .load_tensor("model.proj_out.weight", device, dtype)?
            .squeeze(2)?
            .transpose(0, 1)?
            .contiguous()?;
        let proj_out_b = st.load_tensor("model.proj_out.bias", device, dtype)?;
        let proj_out = Linear::new(proj_out_w, Some(proj_out_b));

        let prompt_proj = load_linear(&st, "model.prompt_proj.weight", Some("model.prompt_proj.bias"), device, dtype)?;
        let lyric_proj = load_linear(&st, "model.lyric_proj.weight", Some("model.lyric_proj.bias"), device, dtype)?;
        let flow_head = load_linear(&st, "model.flow_head.weight", Some("model.flow_head.bias"), device, dtype)?;
        let t_embed = TimestepEmbedding::load(&st, "model.t_embed", device, dtype)?;

        let mask_embed = st.load_tensor("model.embeddings.mask_embed.weight", device, dtype)?;
        let time_embed = st.load_tensor("model.embeddings.time_embed.weight", device, dtype)?;
        let music_token_embed = st.load_tensor("model.embeddings.ace_music_token_embed.weight", device, dtype)?;
        let music_token_proj = load_linear(&st, "model.embeddings.ace_music_token_proj.weight", None, device, dtype)?;
        let vocal_null_token = st.load_tensor("model.vocal_ref_encoder.null_token", device, dtype)?;
        // silence_latents: [1, 10000, 128] F32 -> squeeze(0) -> [10000, 128] F32
        let silence_latents = st.load_tensor("silence_latents", device, DType::F32)?.squeeze(0)?;

        Ok(Self {
            tokenizer,
            prompt_encoder,
            lyrics_encoder,
            layers,
            final_norm,
            target_proj,
            src_proj,
            proj_in,
            proj_out,
            prompt_proj,
            lyric_proj,
            flow_head,
            t_embed,
            mask_embed,
            time_embed,
            music_token_embed,
            music_token_proj,
            vocal_null_token,
            silence_latents,
            cfg,
            device: device.clone(),
            dtype,
        })
    }

    pub fn encode_conditions(
        &self,
        caption: &str,
        lyrics: &str,
        duration_seconds: f64,
        bpm: Option<u32>,
        timesignature: Option<&str>,
        keyscale: Option<&str>,
        vocal_language: Option<&str>,
    ) -> Result<(Tensor, Tensor)> {
        let (prompt_text, lyric_text) = format_dit_condition(
            caption,
            lyrics,
            duration_seconds,
            bpm,
            timesignature,
            keyscale,
            vocal_language,
        );
        let enc_p = self
            .tokenizer
            .encode(prompt_text.as_str(), false)
            .map_err(|e| candle_core::Error::Msg(format!("Prompt tokenize failed: {e}")))?;
        let mut p_ids = enc_p.get_ids().to_vec();
        p_ids.truncate(512);

        let enc_l = self
            .tokenizer
            .encode(lyric_text.as_str(), false)
            .map_err(|e| candle_core::Error::Msg(format!("Lyrics tokenize failed: {e}")))?;
        let mut l_ids = enc_l.get_ids().to_vec();
        l_ids.truncate(2048);

        let p_h = self.prompt_encoder.encode(&p_ids, &self.device, self.dtype)?;
        let l_h = self.lyrics_encoder.encode(&l_ids, &self.device, self.dtype)?;
        Ok((p_h, l_h))
    }

    /// Run one streaming window (`<= 768` frames) with 16-NFE AB3 flow-matching ODE solver.
    pub fn generate_window(
        &self,
        music_tokens: &[u32],
        prompt_h: &Tensor,
        lyric_h: &Tensor,
        reference: Option<&Tensor>,
        redo: usize,
        steps: usize,
        shift: f64,
        seed: u64,
    ) -> Result<Tensor> {
        let frames = music_tokens.len();
        let ref_len = reference.map(|r| r.dim(0).unwrap_or(0)).unwrap_or(0);
        let locked = ref_len.saturating_sub(redo);

        // Build source silence prefix [frames, 128]
        let sil_len = self.silence_latents.dim(0)?;
        let source = if frames <= sil_len {
            self.silence_latents.narrow(0, 0, frames)?
        } else {
            let reps = (frames + sil_len - 1) / sil_len;
            let refs: Vec<&Tensor> = (0..reps).map(|_| &self.silence_latents).collect();
            Tensor::cat(&refs, 0)?.narrow(0, 0, frames)?
        };

        // Deterministic Gaussian noise [frames, 128] F32
        let mut rng = DeterministicRng::new(seed);
        let noise_vals = rng.randn_vec(frames * LATENT_DIM);
        let noise = Tensor::from_vec(noise_vals, (frames, LATENT_DIM), &self.device)?;

        // Prepare ODE-invariant projections once per window
        let time_table_len = self.time_embed.dim(0)?;
        let marks: Vec<u32> = (0..frames)
            .map(|p| {
                if p % 5 == 0 {
                    ((p / 5) + 1).min(time_table_len - 1) as u32
                } else {
                    0u32
                }
            })
            .collect();
        let marks_t = Tensor::from_vec(marks, (frames,), &self.device)?;
        let ones_mask = Tensor::ones((frames,), DType::U32, &self.device)?;
        let codes_t = Tensor::from_vec(music_tokens.to_vec(), (frames,), &self.device)?;

        let src_emb = self.src_proj.forward(&source.to_dtype(self.dtype)?)?;
        let mask_emb = self.mask_embed.index_select(&ones_mask, 0)?;
        let time_emb = self.time_embed.index_select(&marks_t, 0)?;
        let static_tail = Tensor::cat(&[&src_emb, &mask_emb, &time_emb], D::Minus1)?; // [frames, 3*H]
        let music_h = self
            .music_token_proj
            .forward(&self.music_token_embed.index_select(&codes_t, 0)?)?; // [frames, H]

        let p_proj = self.prompt_proj.forward(prompt_h)?;
        let l_proj = self.lyric_proj.forward(lyric_h)?;
        let prefix_h = Tensor::cat(&[&p_proj, &l_proj, &self.vocal_null_token], 1)?;
        let prefix_len = prefix_h.dim(1)?;
        let total_len = prefix_len + 1 + frames;
        let audio_start = prefix_len + 1;

        let (cos, sin) = build_partial_rope_cos_sin(
            total_len,
            0,
            self.cfg.rotary_dim(),
            self.cfg.rope_theta,
            &self.device,
            self.dtype,
        )?;
        let rev_vec: Vec<u32> = (0..total_len).rev().map(|i| i as u32).collect();
        let reverse_idx = Tensor::from_vec(rev_vec, (total_len,), &self.device)?;

        let predict_velocity = |x0: &Tensor, eps: &Tensor, raw_t: f32| -> Result<Tensor> {
            let mut state = ((x0 * (1.0 - raw_t as f64))? + (eps * (raw_t as f64))?)?;
            if locked > 0 {
                if let Some(ref_t) = reference {
                    let ref_locked = ref_t.narrow(0, 0, locked)?;
                    let noise_locked = noise.narrow(0, 0, locked)?;
                    let pinned = ((ref_locked * (1.0 - raw_t as f64))? + (noise_locked * (raw_t as f64))?)?;
                    let tail = state.narrow(0, locked, frames - locked)?;
                    state = Tensor::cat(&[&pinned, &tail], 0)?;
                }
            }
            let target_emb = self.target_proj.forward(&state.to_dtype(self.dtype)?)?;
            let audio_4d = Tensor::cat(&[&target_emb, &static_tail], D::Minus1)?;
            let audio_h = (self.proj_in.forward(&audio_4d)? + &music_h)?.unsqueeze(0)?;
            let time_h = self.t_embed.forward(raw_t, self.dtype, &self.device)?;
            let mut hidden = Tensor::cat(&[&prefix_h, &time_h, &audio_h], 1)?;

            for (idx, layer) in self.layers.iter().enumerate() {
                let rev = if idx % 2 == 1 && layer.is_linear() {
                    Some(&reverse_idx)
                } else {
                    None
                };
                hidden = layer.forward_dit(&hidden, &cos, &sin, rev, audio_start)?;
            }
            let normed = self.final_norm.forward(&hidden)?;
            let audio_out = normed.narrow(1, audio_start, frames)?.squeeze(0)?;
            let depatched = self.proj_out.forward(&audio_out)?;
            self.flow_head.forward(&depatched)?.to_dtype(DType::F32)
        };

        // 16-NFE Adams-Bashforth 3rd-order (ab3) with explicit midpoint startup
        let nfe = steps.max(2);
        let intervals = nfe - 1;
        let times = euler_times(intervals, shift);
        let mut x0 = Tensor::zeros_like(&noise)?;
        let mut eps = noise.clone();
        let mut history: Vec<(f64, Tensor)> = Vec::new();

        for idx in 0..intervals {
            let t_now = times[idx];
            let dt = t_now - times[idx + 1];
            let state = ((&x0 * (1.0 - t_now))? + (&eps * t_now)?)?;
            let vel = predict_velocity(&x0, &eps, t_now as f32)?;
            history.insert(0, (t_now, vel.clone()));
            if history.len() > 3 {
                history.truncate(3);
            }

            let increment = if idx == 0 {
                let half_x0 = (&state - (&vel * t_now)?)?;
                let half_eps = (&state + (&vel * (1.0 - t_now))?)?;
                predict_velocity(&half_x0, &half_eps, (t_now - dt * 0.5) as f32)?
            } else {
                let nodes: Vec<f64> = history.iter().map(|(n, _)| *n).collect();
                let weights = adams_bashforth_weights(&nodes, t_now, t_now - dt);
                let mut sum = (&history[0].1 * weights[0])?;
                for j in 1..weights.len() {
                    sum = (sum + (&history[j].1 * weights[j])?)?;
                }
                sum
            };

            x0 = (&state - (&increment * t_now)?)?;
            eps = (&state + (&increment * (1.0 - t_now))?)?;
        }

        // Apply reference lock + linear redo blend
        if let Some(ref_t) = reference {
            if ref_len > 0 {
                let mut parts: Vec<Tensor> = Vec::new();
                if locked > 0 {
                    parts.push(ref_t.narrow(0, 0, locked)?);
                }
                if redo > 0 {
                    let ref_r = ref_t.narrow(0, locked, redo)?;
                    let gen_r = x0.narrow(0, locked, redo)?;
                    let alpha_vals: Vec<f32> = (0..redo)
                        .map(|i| if redo <= 1 { 1.0 } else { i as f32 / (redo - 1) as f32 })
                        .collect();
                    let alpha = Tensor::from_vec(alpha_vals, (redo, 1), &self.device)?;
                    let one_minus = (1.0 - &alpha)?;
                    let blended = (ref_r.broadcast_mul(&one_minus)? + gen_r.broadcast_mul(&alpha)?)?;
                    parts.push(blended);
                }
                if ref_len < frames {
                    parts.push(x0.narrow(0, ref_len, frames - ref_len)?);
                }
                let refs: Vec<&Tensor> = parts.iter().collect();
                x0 = Tensor::cat(&refs, 0)?;
            }
        }

        Ok(x0)
    }

    /// Generate full song latents `[total_frames, 128]` across streaming 768-frame windows.
    pub fn generate_full_latents<F>(
        &self,
        music_tokens: &[u32],
        prompt_h: &Tensor,
        lyric_h: &Tensor,
        steps: usize,
        shift: f64,
        seed: u64,
        mut on_window: F,
    ) -> Result<Tensor>
    where
        F: FnMut(usize, usize),
    {
        let total = music_tokens.len();
        if total <= WINDOW_FRAMES {
            on_window(1, 1);
            return self.generate_window(music_tokens, prompt_h, lyric_h, None, 0, steps, shift, seed);
        }

        let stride = WINDOW_FRAMES - WINDOW_OVERLAP; // 512
        let mut starts = Vec::new();
        let mut pos = 0usize;
        while pos < total {
            starts.push(pos);
            if pos + WINDOW_FRAMES >= total {
                break;
            }
            pos += stride;
        }
        let num_windows = starts.len();
        let mut acc: Option<Tensor> = None;

        for (w_idx, &start) in starts.iter().enumerate() {
            on_window(w_idx + 1, num_windows);
            let end = total.min(start + WINDOW_FRAMES);
            let tok_slice = &music_tokens[start..end];
            if let Some(prev) = acc.take() {
                let prev_len = prev.dim(0)?;
                let ov = prev_len.saturating_sub(start);
                let ref_slice = prev.narrow(0, start, ov)?;
                let redo = WINDOW_REDO.min(ov);
                let win_out = self.generate_window(
                    tok_slice,
                    prompt_h,
                    lyric_h,
                    Some(&ref_slice),
                    redo,
                    steps,
                    shift,
                    seed.wrapping_add(w_idx as u64 + 1),
                )?;
                let keep_prev = prev.narrow(0, 0, start)?;
                acc = Some(Tensor::cat(&[&keep_prev, &win_out], 0)?);
            } else {
                acc = Some(self.generate_window(
                    tok_slice,
                    prompt_h,
                    lyric_h,
                    None,
                    0,
                    steps,
                    shift,
                    seed,
                )?);
            }
        }

        Ok(acc.unwrap())
    }
}

fn euler_times(intervals: usize, shift: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(intervals + 1);
    for i in 0..=intervals {
        let u = 1.0 - (i as f64) / (intervals as f64);
        let t = shift * u / (1.0 + (shift - 1.0) * u);
        out.push(t);
    }
    out
}

fn adams_bashforth_weights(nodes: &[f64], start: f64, end: f64) -> Vec<f64> {
    let middle = 0.5 * (start + end);
    let half = 0.5 * (start - end);
    let inv_sqrt3 = 1.0 / 3.0f64.sqrt();
    let pts = [middle - half * inv_sqrt3, middle + half * inv_sqrt3];

    let mut weights = Vec::with_capacity(nodes.len());
    for i in 0..nodes.len() {
        let mut sum = 0.0f64;
        for &x in &pts {
            let mut val = 1.0f64;
            for (j, &nj) in nodes.iter().enumerate() {
                if j != i {
                    val *= (x - nj) / (nodes[i] - nj);
                }
            }
            sum += val;
        }
        weights.push(sum * 0.5);
    }
    weights
}
