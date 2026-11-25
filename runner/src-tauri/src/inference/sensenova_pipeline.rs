//! Pure-Rust Candle Text-to-Image & Single/Multi-Reference Image Editing Pipeline for
//! `SenseNova-U1.6-8B-MoT` (and compatible `SenseNova-U1.5-8B-MoT` / `TailSteer` / `Native INT8-ConvRot`
//! checkpoints + 4-step/8-step `.safetensors` LoRAs).
//!
//! Zero Python, zero pickle, strictly `.safetensors`-only.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::{AddedToken, Tokenizer};

use crate::inference::sensenova_mot::{Precomputed3DRope, SenseNovaMotModel};
use crate::inference::InferenceError;

/// Official SenseNova-U1.6 / U1.5 system prompt for image generation and editing (`utils.py`).
pub const SENSENOVA_SYSTEM_MESSAGE_FOR_GEN: &str = "You are an image generation and editing assistant that accurately understands and executes user intent.\n\nYou support two modes:\n\n1. Think Mode:\nIf the task requires reasoning, you MUST start with a <think></think> block. Put all reasoning inside the block using plain text. DO NOT include any image tags. Keep it reasonable and directly useful for producing the final image.\n\n2. Non-Think Mode:\nIf no reasoning is needed, directly produce the final image.\n\nTask Types:\n\nA. Text-to-Image Generation:\n- Generate a high-quality image based on the user's description.\n- Ensure visual clarity, semantic consistency, and completeness.\n- DO NOT introduce elements that contradict or override the user's intent.\n\nB. Image Editing:\n- Use the provided image(s) as input or reference for modification or transformation.\n- The result can be an edited image or a new image based on the reference(s).\n- Preserve all unspecified attributes unless explicitly changed.\n\nGeneral Rules:\n- For any visible text in the image, follow the language specified for the rendered text in the user's description, not the language of the prompt. If no language is specified, use the user's input language.";

pub const IMG_START_TOKEN: &str = "<img>";
pub const IMG_END_TOKEN: &str = "</img>";
pub const IMG_CONTEXT_TOKEN: &str = "<IMG_CONTEXT>";
pub const DEFAULT_IMG_START_TOKEN_ID: u32 = 151_670;
pub const DEFAULT_IMG_CONTEXT_TOKEN_ID: u32 = 151_669;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const CELL_FACTOR: usize = 32; // patch_size (16) * merge_size (2)

/// Classifier-free guidance norm rescaling mode matching SenseNova-U1.6 CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SenseNovaCfgNorm {
    None,
    Global,
    Channel,
    CfgZeroStar,
}

impl SenseNovaCfgNorm {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("global") => Self::Global,
            Some("channel") => Self::Channel,
            Some("cfg_zero_star") | Some("cfg-zero-star") => Self::CfgZeroStar,
            _ => Self::None,
        }
    }
}

/// Configuration for a SenseNova-U1.6 / U1.5 image generation or editing job.
#[derive(Debug, Clone)]
pub struct SenseNovaImageConfig {
    /// Directory containing SenseNova `.safetensors` checkpoint + tokenizer (`vocab.json`/`merges.txt`),
    /// OR path to a consolidated `.safetensors` file (e.g. `SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors`).
    pub model_path: PathBuf,
    /// Optional `.safetensors` LoRA path (e.g. `SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors`).
    pub lora_path: Option<PathBuf>,
    /// LoRA merge strength (default `1.0`).
    pub lora_strength: f64,
    /// Explicit output width (multiple of 32). If `None`, derived from `aspect_ratio` + `pixel_budget` (or source image).
    pub width: Option<usize>,
    /// Explicit output height (multiple of 32).
    pub height: Option<usize>,
    /// Optional aspect ratio string (`"16:9"`, `"1:1"`, `"9:16"`, `"3:2"`, `"4:3"`, etc.).
    pub aspect_ratio: Option<String>,
    /// Pixel budget for aspect-ratio sizing (default `1024 * 1024` = 1M; supports up to `4096 * 4096` = 16M).
    pub pixel_budget: usize,
    /// Flow-matching Euler denoising steps (`4` with 4-step LoRA, `8` with 8-step LoRA, `50` base).
    pub num_steps: usize,
    /// Text CFG guidance scale (`1.0` with distilled LoRA, `4.0` base).
    pub cfg_scale: f64,
    /// Image CFG scale for editing (`1.0` disables separate image CFG branch).
    pub img_cfg_scale: f64,
    /// CFG rescaling norm mode (`none`, `global`, `channel`, `cfg_zero_star`).
    pub cfg_norm: SenseNovaCfgNorm,
    /// Timestep shift factor (default `3.0`).
    pub timestep_shift: f64,
    /// CFG active timestep interval `[lo, hi]` (default `(0.0, 1.0)`).
    pub cfg_interval: (f64, f64),
    /// Deterministic RNG seed.
    pub seed: u64,
}

impl Default for SenseNovaImageConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            lora_path: None,
            lora_strength: 1.0,
            width: None,
            height: None,
            aspect_ratio: None,
            pixel_budget: 1024 * 1024,
            num_steps: 50,
            cfg_scale: 4.0,
            img_cfg_scale: 1.0,
            cfg_norm: SenseNovaCfgNorm::None,
            timestep_shift: 3.0,
            cfg_interval: (0.0, 1.0),
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SenseNovaImageResult {
    pub output_path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub num_steps: usize,
    pub is_edit: bool,
    pub num_references: usize,
    pub elapsed_secs: f64,
    pub model_variant: String,
}

/// Resolves canonical SenseNova model/variant aliases to `(checkpoint_filename_or_dir, optional_lora_filename, default_steps, default_cfg)`.
pub fn resolve_sensenova_variant(
    model_id: &str,
    fast_lora: Option<&str>,
) -> (&'static str, Option<&'static str>, usize, f64) {
    let m = model_id.trim().to_ascii_lowercase();
    let ckpt = if m.contains("u1.5") && m.contains("tailsteer") {
        "SenseNova-U1.5-8B-MoT-TailSteer"
    } else if m.contains("u1.5") {
        "SenseNova-U1.5-8B-MoT"
    } else if m.contains("fp8") || m.contains("e4m3") {
        "SenseNova-U1.6-FP8-E4M3FN-W8A8.safetensors"
    } else if m.contains("int8") || m.contains("convrot") {
        "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors"
    } else if m.contains("bf16") && m.contains("native") {
        "SenseNova-U1.6-BF16.safetensors"
    } else {
        "SenseNova-U1.6-8B-MoT"
    };

    let lora_choice = fast_lora.map(|s| s.trim().to_ascii_lowercase());
    let is_u15 = m.contains("u1.5");
    match lora_choice.as_deref() {
        Some("4step") | Some("4-step") | Some("turbo") => {
            if is_u15 {
                (ckpt, Some("SenseNova-U1.5-8B-MoT-LoRA-8step-V2.safetensors"), 8, 1.0)
            } else {
                (ckpt, Some("SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors"), 4, 1.0)
            }
        }
        Some("8step") | Some("8-step") | Some("fast") => {
            if is_u15 {
                (ckpt, Some("SenseNova-U1.5-8B-MoT-LoRA-8step-V2.safetensors"), 8, 1.0)
            } else {
                (ckpt, Some("SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors"), 8, 1.0)
            }
        }
        Some("none") | Some("off") | Some("base") => (ckpt, None, 50, 4.0),
        _ => {
            if m.contains("4step") || m.contains("turbo") {
                (ckpt, Some("SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors"), 4, 1.0)
            } else if m.contains("8step") {
                let l = if is_u15 {
                    "SenseNova-U1.5-8B-MoT-LoRA-8step-V2.safetensors"
                } else {
                    "SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors"
                };
                (ckpt, Some(l), 8, 1.0)
            } else {
                (ckpt, None, 50, 4.0)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Resolution & Geometry Helpers (Official `smart_resize` + `calculate_image_size`)
// ---------------------------------------------------------------------------

/// Official `smart_resize` (`utils.py` lines 48–73): returns `(resized_h, resized_w)` divisible by `factor`.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), InferenceError> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(InferenceError::Config("Image dimensions and factor must be > 0".into()));
    }
    let ratio = (height.max(width) as f64) / (height.min(width) as f64);
    if ratio > 200.0 {
        return Err(InferenceError::Config(format!(
            "Aspect ratio {:.1} exceeds 200:1 limit",
            ratio
        )));
    }
    let round_by = |n: f64| ((n / factor as f64).round() as usize) * factor;
    let ceil_by = |n: f64| ((n / factor as f64).ceil() as usize) * factor;
    let floor_by = |n: f64| ((n / factor as f64).floor() as usize) * factor;

    let mut h_bar = factor.max(round_by(height as f64));
    let mut w_bar = factor.max(round_by(width as f64));
    if h_bar * w_bar > max_pixels {
        let beta = ((height as f64 * width as f64) / max_pixels as f64).sqrt();
        h_bar = factor.max(floor_by(height as f64 / beta));
        w_bar = factor.max(floor_by(width as f64 / beta));
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height as f64 * width as f64)).sqrt();
        h_bar = ceil_by(height as f64 * beta);
        w_bar = ceil_by(width as f64 * beta);
    }
    Ok((h_bar, w_bar))
}

/// Portable exact integer square root (`floor(sqrt(n))`) with no MSRV dependency.
fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros() + 1) / 2);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Official `calculate_image_size` (`resolutions.py` lines 17–26) aligned to `CELL_FACTOR = 32`.
pub fn calculate_image_size(pixel_budget: usize, aspect_ratio: &str) -> Result<(usize, usize), InferenceError> {
    let ar = aspect_ratio.trim();
    let (wr, hr): (u128, u128) = match ar {
        "1:1" => (1, 1),
        "16:9" => (16, 9),
        "9:16" => (9, 16),
        "4:3" => (4, 3),
        "3:4" => (3, 4),
        "3:2" => (3, 2),
        "2:3" => (2, 3),
        "21:9" => (21, 9),
        "2.39:1" => (239, 100),
        other => {
            let (a, b) = other.split_once(':').ok_or_else(|| {
                InferenceError::Config(format!("Invalid aspect_ratio '{}'; expected W:H", other))
            })?;
            let wa: u128 = a.trim().parse().map_err(|_| {
                InferenceError::Config(format!("Invalid aspect_ratio width '{}'", a))
            })?;
            let hb: u128 = b.trim().parse().map_err(|_| {
                InferenceError::Config(format!("Invalid aspect_ratio height '{}'", b))
            })?;
            if wa == 0 || hb == 0 {
                return Err(InferenceError::Config("Aspect ratio parts must be > 0".into()));
            }
            (wa, hb)
        }
    };
    let factor = CELL_FACTOR as u128;
    let ppc = factor * factor;
    let budget = (pixel_budget.clamp(256 * 256, 4096 * 4096)) as u128;
    let w_cells = isqrt_u128((budget * wr) / (ppc * hr)).max(1);
    let h_cells = isqrt_u128((budget * hr) / (ppc * wr)).max(1);
    Ok(((w_cells * factor) as usize, (h_cells * factor) as usize))
}

/// Aligns arbitrary `(w, h)` to nearest positive multiples of 32 (clamped to `[256, 4096]`).
pub fn align_to_cell_grid(w: usize, h: usize) -> (usize, usize) {
    let align = |v: usize| (((v.clamp(256, 4096) + CELL_FACTOR / 2) / CELL_FACTOR).max(1)) * CELL_FACTOR;
    (align(w), align(h))
}

/// Official standard flow-matching time schedule (`modeling_neo_chat.py` lines 443–464).
pub fn build_shifted_timesteps(num_steps: usize, timestep_shift: f64) -> Vec<f64> {
    let n = num_steps.max(1);
    let mut ts = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let t_lin = (i as f64) / (n as f64);
        let sigma = 1.0 - t_lin;
        let sigma_shifted = (timestep_shift * sigma) / (1.0 + (timestep_shift - 1.0) * sigma);
        ts.push(1.0 - sigma_shifted);
    }
    ts
}

/// Official `noise_scale` formula (`modeling_neo_chat.py` lines 1808–1815).
pub fn compute_noise_scale(
    width: usize,
    height: usize,
    patch_size: usize,
    merge_size: usize,
    base_seq_len: usize,
    base_noise_scale: f64,
    max_noise_scale: f64,
) -> f64 {
    let grid_h = (height / patch_size) as f64;
    let grid_w = (width / patch_size) as f64;
    let seq_len = (grid_h * grid_w) / ((merge_size * merge_size) as f64);
    let scale = (seq_len / (base_seq_len.max(1) as f64)).sqrt() * base_noise_scale;
    scale.min(max_noise_scale)
}

// ---------------------------------------------------------------------------
// Tokenizer Loader (Supports `tokenizer.json` OR `vocab.json` + `merges.txt` + `added_tokens.json`)
// ---------------------------------------------------------------------------

pub fn load_sensenova_tokenizer(model_dir: &Path) -> Result<Tokenizer, InferenceError> {
    let tok_json = model_dir.join("tokenizer.json");
    let mut tokenizer = if tok_json.is_file() {
        Tokenizer::from_file(&tok_json)
            .map_err(|e| InferenceError::Config(format!("Failed loading {:?}: {}", tok_json, e)))?
    } else {
        let vocab_path = model_dir.join("vocab.json");
        let merges_path = model_dir.join("merges.txt");
        if !vocab_path.is_file() || !merges_path.is_file() {
            return Err(InferenceError::Config(format!(
                "SenseNova tokenizer missing: expected tokenizer.json or vocab.json+merges.txt in {:?}",
                model_dir
            )));
        }
        let bpe = BPE::from_file(
            vocab_path.to_str().ok_or_else(|| InferenceError::Config("Non-UTF8 vocab path".into()))?,
            merges_path.to_str().ok_or_else(|| InferenceError::Config("Non-UTF8 merges path".into()))?,
        )
        .build()
        .map_err(|e| InferenceError::Config(format!("Failed building SenseNova BPE tokenizer: {}", e)))?;
        let mut tok = Tokenizer::new(bpe);
        tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
        tok.with_decoder(Some(ByteLevelDecoder::default()));

        // Register added_tokens.json sorted strictly by ID so special token IDs match 100%!
        let added_path = model_dir.join("added_tokens.json");
        if added_path.is_file() {
            let raw = std::fs::read_to_string(&added_path)?;
            let map: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&raw)
                .map_err(|e| InferenceError::Config(format!("Invalid added_tokens.json: {}", e)))?;
            let mut by_id: BTreeMap<u32, String> = BTreeMap::new();
            for (k, v) in map {
                if let Some(id) = v.as_u64() {
                    by_id.insert(id as u32, k);
                }
            }
            let special_tokens: Vec<AddedToken> = by_id
                .into_values()
                .map(|s| AddedToken::from(s, true))
                .collect();
            tok.add_special_tokens(&special_tokens);
        }
        tok
    };

    // Ensure core SenseNova special tokens are registered
    let mut missing = Vec::new();
    for &tok_str in &[
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        IMG_CONTEXT_TOKEN,
        IMG_START_TOKEN,
        IMG_END_TOKEN,
    ] {
        if tokenizer.token_to_id(tok_str).is_none() {
            missing.push(AddedToken::from(tok_str, true));
        }
    }
    if !missing.is_empty() {
        tokenizer.add_special_tokens(&missing);
    }

    Ok(tokenizer)
}

/// Formats an official `neo1_0` ChatML (`SeparatorStyle.MPT`) prompt string.
pub fn build_neo_chat_query(system_message: &str, user_prompt: &str, append_text: &str) -> String {
    let mut out = String::with_capacity(system_message.len() + user_prompt.len() + append_text.len() + 96);
    if !system_message.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(system_message);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>user\n");
    out.push_str(user_prompt);
    out.push_str("<|im_end|>\n");
    out.push_str("<|im_start|>assistant\n");
    out.push_str(append_text);
    out
}

/// Inserts `<image>` placeholders into an edit prompt when the caller didn't write them explicitly
/// (matching `it2i_generate` lines 1399–1406).
pub fn normalize_edit_prompt_placeholders(prompt: &str, num_images: usize) -> String {
    let existing = prompt.matches("<image>").count();
    if num_images <= existing {
        return prompt.to_string();
    }
    if existing == 0 && num_images > 1 {
        let mut prefix = String::new();
        for i in 0..num_images {
            prefix.push_str(&format!("Image-{}:<image>\n", i + 1));
        }
        prefix.push_str(prompt);
        prefix
    } else {
        let mut prefix = "<image>\n".repeat(num_images - existing);
        prefix.push_str(prompt);
        prefix
    }
}

/// Replaces each `<image>` marker sequentially with `<img>` + `<IMG_CONTEXT> * (th*tw)` + `</img>`.
pub fn expand_image_placeholders(query: &str, token_counts: &[usize]) -> String {
    let mut out = query.to_string();
    for &n_tok in token_counts {
        if let Some(pos) = out.find("<image>") {
            let mut rep = String::with_capacity(16 + n_tok * IMG_CONTEXT_TOKEN.len());
            rep.push_str(IMG_START_TOKEN);
            for _ in 0..n_tok {
                rep.push_str(IMG_CONTEXT_TOKEN);
            }
            rep.push_str(IMG_END_TOKEN);
            out.replace_range(pos..pos + "<image>".len(), &rep);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Pure-Rust Image I/O & Preprocessing via FFmpeg (Zero Python / Zero PIL)
// ---------------------------------------------------------------------------

fn probe_image_size(path: &Path) -> Result<(usize, usize), InferenceError> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()?;
    if !out.status.success() {
        return Err(InferenceError::Config(format!(
            "ffprobe failed on {:?}: {}",
            path,
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let (w_s, h_s) = line.split_once(',').ok_or_else(|| {
        InferenceError::Config(format!("Unexpected ffprobe output for {:?}: '{}'", path, line))
    })?;
    let w: usize = w_s.trim().parse().map_err(|_| InferenceError::Config("Bad width".into()))?;
    let h: usize = h_s.trim().parse().map_err(|_| InferenceError::Config("Bad height".into()))?;
    Ok((w, h))
}

/// Loads an input/reference image, flattens RGBA onto clean white (matching `utils.py`),
/// smart-resizes to `(resized_h, resized_w)` divisible by 32, ImageNet-normalizes, and
/// returns `(patchified_tensor [grid_h*grid_w, 768], (grid_h, grid_w), (orig_w, orig_h))`.
fn load_reference_image_native(
    path: &Path,
    patch_size: usize,
    min_pixels: usize,
    max_pixels: usize,
    device: &Device,
    dtype: DType,
) -> Result<(Tensor, (usize, usize), (usize, usize)), InferenceError> {
    let (orig_w, orig_h) = probe_image_size(path)?;
    let (resized_h, resized_w) = smart_resize(orig_h, orig_w, CELL_FACTOR, min_pixels, max_pixels)?;

    let vf = format!("scale={}:{}:flags=lanczos,format=rgba", resized_w, resized_h);
    let mut child = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-vf", &vf, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut rgba = Vec::new();
    if let Some(mut stdout) = child.stdout.take() {
        stdout.read_to_end(&mut rgba)?;
    }
    let status = child.wait()?;
    let expected = resized_w * resized_h * 4;
    if !status.success() || rgba.len() < expected {
        return Err(InferenceError::Config(format!(
            "ffmpeg failed decoding reference image {:?} (got {} bytes, expected {})",
            path,
            rgba.len(),
            expected
        )));
    }

    // Flatten RGBA onto white background + ImageNet normalize into CHW planar f32
    let hw = resized_w * resized_h;
    let mut chw = vec![0.0f32; 3 * hw];
    for p in 0..hw {
        let a = rgba[p * 4 + 3] as f32 / 255.0;
        let inv_a = 1.0 - a;
        for c in 0..3 {
            let fg = rgba[p * 4 + c] as f32 / 255.0;
            let blended = fg * a + inv_a; // white background (1.0)
            chw[c * hw + p] = (blended - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
        }
    }

    let grid_h = resized_h / patch_size;
    let grid_w = resized_w / patch_size;
    // Patchify CHW -> [grid_h * grid_w, 3 * patch_size * patch_size] channel-first
    let t = Tensor::from_vec(chw, (1, 3, resized_h, resized_w), device)?.to_dtype(dtype)?;
    let patches = SenseNovaMotModel::patchify(&t, patch_size, true)?.squeeze(0)?;
    Ok((patches, (grid_h, grid_w), (orig_w, orig_h)))
}

fn encode_png_rgb24(output_path: &Path, width: usize, height: usize, rgb24: &[u8]) -> Result<(), InferenceError> {
    if let Some(parent) = output_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let size_arg = format!("{}x{}", width, height);
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &size_arg,
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
        ])
        .arg(output_path)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(rgb24)?;
    }
    let status = child.wait()?;
    if !status.success() {
        return Err(InferenceError::Config(format!(
            "ffmpeg failed encoding output PNG {:?}",
            output_path
        )));
    }
    Ok(())
}

/// Deterministic Box-Muller Gaussian noise `[B, C, H, W]` scaled by `noise_scale`.
fn seeded_randn_scaled(
    shape: (usize, usize, usize, usize),
    seed: u64,
    scale: f64,
    device: &Device,
    dtype: DType,
) -> Result<Tensor, InferenceError> {
    let n = shape.0 * shape.1 * shape.2 * shape.3;
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut data = Vec::with_capacity(n);
    while data.len() < n {
        let u1 = ((next_u64() >> 11) as f64 / ((1u64 << 53) as f64)).max(1e-12);
        let u2 = (next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt() * scale;
        let theta = 2.0 * std::f64::consts::PI * u2;
        data.push((r * theta.cos()) as f32);
        if data.len() < n {
            data.push((r * theta.sin()) as f32);
        }
    }
    Ok(Tensor::from_vec(data, shape, device)?.to_dtype(dtype)?)
}

fn apply_cfg_norm(
    v_pred: &Tensor,
    v_cond: &Tensor,
    mode: SenseNovaCfgNorm,
) -> Result<Tensor, InferenceError> {
    match mode {
        SenseNovaCfgNorm::None | SenseNovaCfgNorm::CfgZeroStar => Ok(v_pred.clone()),
        SenseNovaCfgNorm::Global => {
            let vc = v_cond.to_dtype(DType::F32)?;
            let vp = v_pred.to_dtype(DType::F32)?;
            let n_c = vc.sqr()?.sum_keepdim(2)?.sum_keepdim(1)?.sqrt()?;
            let n_p = (vp.sqr()?.sum_keepdim(2)?.sum_keepdim(1)?.sqrt()? + 1e-8)?;
            let scale = n_c.broadcast_div(&n_p)?.clamp(0.0, 1.0)?;
            Ok(vp.broadcast_mul(&scale)?.to_dtype(v_pred.dtype())?)
        }
        SenseNovaCfgNorm::Channel => {
            let vc = v_cond.to_dtype(DType::F32)?;
            let vp = v_pred.to_dtype(DType::F32)?;
            let n_c = vc.sqr()?.sum_keepdim(2)?.sqrt()?;
            let n_p = (vp.sqr()?.sum_keepdim(2)?.sqrt()? + 1e-8)?;
            let scale = n_c.broadcast_div(&n_p)?.clamp(0.0, 1.0)?;
            Ok(vp.broadcast_mul(&scale)?.to_dtype(v_pred.dtype())?)
        }
    }
}

// ---------------------------------------------------------------------------
// Resident GPU Model Cache & Pipeline Entry Point
// ---------------------------------------------------------------------------

struct ResidentSenseNova {
    cache_key: String,
    model: SenseNovaMotModel,
    tokenizer: Tokenizer,
    img_start_id: u32,
    img_context_id: u32,
}

static RESIDENT_SENSENOVA: OnceLock<Mutex<Option<ResidentSenseNova>>> = OnceLock::new();

/// Drops resident SenseNova-U1.6 GPU weights so other pipelines (MiniMax-H3 / SeedVR2 / ACE-Step) can reclaim VRAM.
pub fn clear_resident_sensenova_cache() {
    if let Some(m) = RESIDENT_SENSENOVA.get() {
        if let Ok(mut guard) = m.lock() {
            if guard.is_some() {
                println!("[SenseNova-U1.6] Clearing resident GPU cache to free VRAM");
                *guard = None;
            }
        }
    }
}

/// Resolves local `.safetensors` checkpoint + optional 4-step/8-step LoRA paths inside the RTI model store.
/// Returns `(model_path, lora_path, default_steps, default_cfg)`.
pub fn resolve_sensenova_local_paths(
    model_id: &str,
    fast_lora: Option<&str>,
    models_root: &Path,
) -> Result<(PathBuf, Option<PathBuf>, usize, f64), InferenceError> {
    let (preferred_ckpt, preferred_lora, default_steps, default_cfg) =
        resolve_sensenova_variant(model_id, fast_lora);

    let search_dirs = [
        models_root.join("sensenova-u1.6-8b-mot"),
        models_root.join("SenseNova-U1.6-8B-MoT"),
        models_root.join("sensenova"),
        models_root.to_path_buf(),
    ];

    // 1. Try exact requested checkpoint first
    let mut resolved_model: Option<PathBuf> = None;
    for dir in &search_dirs {
        let cand = dir.join(preferred_ckpt);
        if cand.exists() {
            resolved_model = Some(cand);
            break;
        }
    }

    // 2. Fallback to any available SenseNova-U1.6 .safetensors weight or sharded directory
    if resolved_model.is_none() {
        let fallbacks = [
            "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors",
            "SenseNova-U1.6-FP8-E4M3FN-W8A8.safetensors",
            "SenseNova-U1.6-BF16.safetensors",
            "SenseNova-U1.6-8B-MoT",
            "model.safetensors.index.json",
        ];
        'outer: for dir in &search_dirs {
            for fb in &fallbacks {
                let cand = dir.join(fb);
                if cand.exists() {
                    resolved_model = Some(if *fb == "model.safetensors.index.json" {
                        dir.clone()
                    } else {
                        cand
                    });
                    break 'outer;
                }
            }
        }
    }

    let model_path = resolved_model.ok_or_else(|| {
        InferenceError::Config(format!(
            "SenseNova-U1.6 weights not found in {:?} (expected '{}' or Native INT8/FP8/BF16 .safetensors in sensenova-u1.6-8b-mot/)",
            models_root, preferred_ckpt
        ))
    })?;

    // 3. Resolve optional 4-step / 8-step `.safetensors` LoRA if requested
    let lora_path = if let Some(lora_name) = preferred_lora {
        let comfy_alt = lora_name.replace(".safetensors", "-ComfyUI.safetensors");
        let mut found = None;
        'lora: for dir in &search_dirs {
            for name in [lora_name, comfy_alt.as_str()] {
                let p1 = dir.join(name);
                if p1.is_file() {
                    found = Some(p1);
                    break 'lora;
                }
                let p2 = dir.join("loras").join(name);
                if p2.is_file() {
                    found = Some(p2);
                    break 'lora;
                }
            }
        }
        if found.is_none() {
            return Err(InferenceError::Config(format!(
                "Requested SenseNova LoRA '{}' not found in {:?}/sensenova-u1.6-8b-mot/",
                lora_name, models_root
            )));
        }
        found
    } else {
        None
    };

    Ok((model_path, lora_path, default_steps, default_cfg))
}

pub struct SenseNovaImagePipeline {
    pub config: SenseNovaImageConfig,
}

impl SenseNovaImagePipeline {
    pub fn new(config: SenseNovaImageConfig) -> Self {
        Self { config }
    }

    fn select_device_and_dtype() -> (Device, DType) {
        #[cfg(feature = "cuda")]
        if let Ok(dev) = Device::new_cuda(0) {
            return (dev, DType::BF16);
        }
        (Device::Cpu, DType::F32)
    }

    /// Runs pure-Rust SenseNova-U1.6 Text-to-Image (when `reference_images` is empty)
    /// or Single/Multi-Reference Image Editing (when `reference_images` has 1..N images).
    pub fn generate_or_edit<F>(
        &self,
        prompt: &str,
        reference_images: &[PathBuf],
        output_path: &Path,
        mut on_progress: F,
    ) -> Result<SenseNovaImageResult, InferenceError>
    where
        F: FnMut(f32, &str),
    {
        let t0 = Instant::now();
        let is_edit = !reference_images.is_empty();
        on_progress(0.05, "Loading SenseNova-U1.6 MoT safetensors checkpoint");

        // Free VRAM held by video/audio/upscaler caches before loading SenseNova-U1.6
        crate::inference::minimax_pipeline::clear_resident_minimax_cache();
        crate::inference::acestep_pipeline::clear_resident_acestep_cache();
        crate::inference::seedvr2_pipeline::clear_resident_seedvr2_cache();

        let (device, dtype) = Self::select_device_and_dtype();
        let tok_dir = if self.config.model_path.is_file() {
            self.config.model_path.parent().unwrap_or_else(|| Path::new("."))
        } else {
            self.config.model_path.as_path()
        };
        let cache_key = format!(
            "{}|{}|{:.4}",
            self.config.model_path.display(),
            self.config
                .lora_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            self.config.lora_strength
        );

        let guard_mutex = RESIDENT_SENSENOVA.get_or_init(|| Mutex::new(None));
        let mut guard = guard_mutex
            .lock()
            .map_err(|_| InferenceError::Config("Resident SenseNova cache lock poisoned".into()))?;

        let need_reload = guard
            .as_ref()
            .map(|r| r.cache_key != cache_key)
            .unwrap_or(true);
        if need_reload {
            *guard = None; // Release previous GPU VRAM before allocating new weights
            let tokenizer = load_sensenova_tokenizer(tok_dir)?;
            let img_start_id = tokenizer
                .token_to_id(IMG_START_TOKEN)
                .unwrap_or(DEFAULT_IMG_START_TOKEN_ID);
            let img_context_id = tokenizer
                .token_to_id(IMG_CONTEXT_TOKEN)
                .unwrap_or(DEFAULT_IMG_CONTEXT_TOKEN_ID);
            let model = SenseNovaMotModel::load(
                &self.config.model_path,
                self.config.lora_path.as_deref(),
                self.config.lora_strength,
                &device,
                dtype,
            )?;
            *guard = Some(ResidentSenseNova {
                cache_key,
                model,
                tokenizer,
                img_start_id,
                img_context_id,
            });
        }

        let res = guard.as_ref().unwrap();
        let model = &res.model;
        let tokenizer = &res.tokenizer;
        let ps = model.config.patch_size;
        let ms = model.config.merge_size();
        let cell = model.config.cell_size();

        // 1. Load & preprocess reference image(s) if editing
        let mut ref_patches_list = Vec::new();
        let mut ref_grids = Vec::new();
        let mut ref_token_counts = Vec::new();
        let mut first_ref_orig_size: Option<(usize, usize)> = None;

        if is_edit {
            on_progress(0.12, "Preprocessing reference image(s) for NEO-unify editing");
            let max_in_pix = (2048 * 2048).min((4096 * 4096) / reference_images.len().max(1));
            for ref_p in reference_images {
                let (patches, ghw, orig_wh) = load_reference_image_native(
                    ref_p,
                    ps,
                    512 * 512,
                    max_in_pix,
                    &model.device,
                    model.dtype,
                )?;
                if first_ref_orig_size.is_none() {
                    first_ref_orig_size = Some(orig_wh);
                }
                ref_token_counts.push((ghw.0 / ms) * (ghw.1 / ms));
                ref_grids.push(ghw);
                ref_patches_list.push(patches);
            }
        }
        let ref_pixel_values = if ref_patches_list.is_empty() {
            None
        } else if ref_patches_list.len() == 1 {
            Some(ref_patches_list.pop().unwrap())
        } else {
            Some(Tensor::cat(&ref_patches_list, 0)?)
        };

        // 2. Resolve output `(width, height)` aligned to 32-pixel cell grid
        let (out_w, out_h) = match (self.config.width, self.config.height) {
            (Some(w), Some(h)) => align_to_cell_grid(w, h),
            _ => {
                if let Some(ar) = &self.config.aspect_ratio {
                    calculate_image_size(self.config.pixel_budget, ar)?
                } else if let Some((rw, rh)) = first_ref_orig_size {
                    let (sh, sw) = smart_resize(
                        rh,
                        rw,
                        CELL_FACTOR,
                        self.config.pixel_budget,
                        self.config.pixel_budget,
                    )?;
                    (sw, sh)
                } else {
                    calculate_image_size(self.config.pixel_budget, "1:1")?
                }
            }
        };
        let token_h = out_h / cell;
        let token_w = out_w / cell;

        // 3. Build prompts & prefill understanding prefix KV cache(s) ONCE!
        on_progress(0.18, "Encoding prompt & prefix KV cache (understanding branch)");
        let cfg_scale = self.config.cfg_scale;
        let img_cfg_scale = self.config.img_cfg_scale;
        let needs_cfg = if is_edit {
            !(cfg_scale == 1.0 && img_cfg_scale == 1.0)
        } else {
            cfg_scale > 1.0
        };
        let needs_img_cond = is_edit && needs_cfg && (img_cfg_scale == 1.0 || (cfg_scale - img_cfg_scale).abs() > 1e-6);
        let needs_full_uncond = (!is_edit && needs_cfg) || (is_edit && needs_cfg && img_cfg_scale != 1.0);

        let user_text = if is_edit {
            normalize_edit_prompt_placeholders(prompt, reference_images.len())
        } else {
            prompt.to_string()
        };
        let append_cond = format!("<think>\n\n</think>\n\n{}", IMG_START_TOKEN);
        let mut query_cond = build_neo_chat_query(SENSENOVA_SYSTEM_MESSAGE_FOR_GEN, &user_text, &append_cond);
        if is_edit {
            query_cond = expand_image_placeholders(&query_cond, &ref_token_counts);
        }

        let encode_ids = |text: &str| -> Result<Vec<u32>, InferenceError> {
            let enc = tokenizer
                .encode(text, false)
                .map_err(|e| InferenceError::Config(format!("SenseNova tokenization error: {}", e)))?;
            Ok(enc.get_ids().to_vec())
        };

        let cond_ids = encode_ids(&query_cond)?;
        let (kv_cond, max_t_cond) = model.prefill_prefix(
            &cond_ids,
            res.img_start_id,
            res.img_context_id,
            ref_pixel_values.as_ref(),
            if is_edit { Some(ref_grids.as_slice()) } else { None },
        )?;
        let (gt_c, gh_c, gw_c) = SenseNovaMotModel::build_gen_image_indexes(token_h, token_w, max_t_cond + 1);
        let rope_cond = Precomputed3DRope::build(&gt_c, &gh_c, &gw_c, &model.config, &model.device, model.dtype)?;

        let kv_img_cond_pair = if needs_img_cond {
            let img_only = "<image>".repeat(reference_images.len());
            let q = expand_image_placeholders(
                &build_neo_chat_query("", &img_only, IMG_START_TOKEN),
                &ref_token_counts,
            );
            let ids = encode_ids(&q)?;
            let (kv, mt) = model.prefill_prefix(
                &ids,
                res.img_start_id,
                res.img_context_id,
                ref_pixel_values.as_ref(),
                Some(ref_grids.as_slice()),
            )?;
            let (gt, gh, gw) = SenseNovaMotModel::build_gen_image_indexes(token_h, token_w, mt + 1);
            let rope = Precomputed3DRope::build(&gt, &gh, &gw, &model.config, &model.device, model.dtype)?;
            Some((kv, rope))
        } else {
            None
        };

        let kv_uncond_pair = if needs_full_uncond {
            let q = build_neo_chat_query("", "", IMG_START_TOKEN);
            let ids = encode_ids(&q)?;
            let (kv, mt) = model.prefill_prefix(&ids, res.img_start_id, res.img_context_id, None, None)?;
            let (gt, gh, gw) = SenseNovaMotModel::build_gen_image_indexes(token_h, token_w, mt + 1);
            let rope = Precomputed3DRope::build(&gt, &gh, &gw, &model.config, &model.device, model.dtype)?;
            Some((kv, rope))
        } else {
            None
        };

        // 4. Flow-Matching Euler Denoising Loop (`_mot_gen` branch only!)
        let noise_scale = compute_noise_scale(
            out_w,
            out_h,
            ps,
            ms,
            model.config.noise_scale_base_image_seq_len,
            model.config.noise_scale,
            model.config.noise_scale_max_value,
        );
        let mut image_pred = seeded_randn_scaled((1, 3, out_h, out_w), self.config.seed, noise_scale, &model.device, model.dtype)?;
        let num_steps = self.config.num_steps.max(1);
        let timesteps = build_shifted_timesteps(num_steps, self.config.timestep_shift);
        let t_eps = model.config.t_eps;

        for step_i in 0..num_steps {
            let frac = 0.25 + 0.68 * (step_i as f32 / num_steps as f32);
            on_progress(
                frac,
                &format!(
                    "SenseNova-U1.6 denoising step {}/{} ({}x{})",
                    step_i + 1,
                    num_steps,
                    out_w,
                    out_h
                ),
            );
            let t = timesteps[step_i];
            let t_next = timesteps[step_i + 1];
            let dt = t_next - t;

            let z = SenseNovaMotModel::patchify(&image_pred, cell, false)?;
            let gen_embeds = model.build_gen_step_embeds(&image_pred, t, noise_scale)?;
            let out_cond = model.predict_v(&gen_embeds, &rope_cond, &kv_cond, t, &z, out_w, out_h, t_eps)?;

            let in_cfg_interval = (t >= self.config.cfg_interval.0 && t <= self.config.cfg_interval.1)
                || self.config.cfg_interval.0 == 0.0;

            let v_pred = if !needs_cfg || !in_cfg_interval {
                out_cond
            } else if !is_edit {
                let (kv_u, rope_u) = kv_uncond_pair.as_ref().unwrap();
                let out_uncond = model.predict_v(&gen_embeds, rope_u, kv_u, t, &z, out_w, out_h, t_eps)?;
                if self.config.cfg_norm == SenseNovaCfgNorm::CfgZeroStar {
                    if step_i == 0 {
                        (out_cond * 0.0)?
                    } else {
                        let p_f = out_cond.to_dtype(DType::F32)?;
                        let n_f = out_uncond.to_dtype(DType::F32)?;
                        let dot = (&p_f * &n_f)?.sum_all()?;
                        let sq = (n_f.sqr()?.sum_all()? + 1e-8)?;
                        let alpha = (dot / sq)?.to_scalar::<f32>()? as f64;
                        let n_scaled = (n_f * alpha)?;
                        let guided = (&n_scaled + ((p_f - &n_scaled)? * cfg_scale)?)?;
                        guided.to_dtype(model.dtype)?
                    }
                } else {
                    let guided = (&out_uncond + ((&out_cond - &out_uncond)? * cfg_scale)?)?;
                    apply_cfg_norm(&guided, &out_cond, self.config.cfg_norm)?
                }
            } else if img_cfg_scale == 1.0 {
                let (kv_ic, rope_ic) = kv_img_cond_pair.as_ref().unwrap();
                let out_ic = model.predict_v(&gen_embeds, rope_ic, kv_ic, t, &z, out_w, out_h, t_eps)?;
                let guided = (&out_ic + ((&out_cond - &out_ic)? * cfg_scale)?)?;
                apply_cfg_norm(&guided, &out_cond, self.config.cfg_norm)?
            } else if (cfg_scale - img_cfg_scale).abs() < 1e-6 {
                let (kv_u, rope_u) = kv_uncond_pair.as_ref().unwrap();
                let out_u = model.predict_v(&gen_embeds, rope_u, kv_u, t, &z, out_w, out_h, t_eps)?;
                let guided = (&out_u + ((&out_cond - &out_u)? * cfg_scale)?)?;
                apply_cfg_norm(&guided, &out_cond, self.config.cfg_norm)?
            } else {
                let (kv_ic, rope_ic) = kv_img_cond_pair.as_ref().unwrap();
                let (kv_u, rope_u) = kv_uncond_pair.as_ref().unwrap();
                let out_ic = model.predict_v(&gen_embeds, rope_ic, kv_ic, t, &z, out_w, out_h, t_eps)?;
                let out_u = model.predict_v(&gen_embeds, rope_u, kv_u, t, &z, out_w, out_h, t_eps)?;
                let guided = ((&out_u + ((&out_cond - &out_ic)? * cfg_scale)?)?
                    + ((&out_ic - &out_u)? * img_cfg_scale)?)?;
                apply_cfg_norm(&guided, &out_cond, self.config.cfg_norm)?
            };

            let z_next = (z.to_dtype(DType::F32)? + (v_pred.to_dtype(DType::F32)? * dt)?)?
                .to_dtype(model.dtype)?;
            image_pred = SenseNovaMotModel::unpatchify(&z_next, cell, out_h, out_w)?;
        }

        // 5. Denormalize `[-1, 1] -> [0, 255]` RGB24 & write PNG
        on_progress(0.95, "Encoding restored SenseNova-U1.6 PNG");
        let hwc = ((image_pred.squeeze(0)?.to_dtype(DType::F32)? * 0.5)? + 0.5)?
            .clamp(0.0, 1.0)?
            .permute((1, 2, 0))?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let rgb24: Vec<u8> = hwc.into_iter().map(|v| (v * 255.0).round() as u8).collect();
        encode_png_rgb24(output_path, out_w, out_h, &rgb24)?;

        on_progress(1.0, "SenseNova-U1.6 image generation complete");
        Ok(SenseNovaImageResult {
            output_path: output_path.to_path_buf(),
            width: out_w,
            height: out_h,
            num_steps,
            is_edit,
            num_references: reference_images.len(),
            elapsed_secs: t0.elapsed().as_secs_f64(),
            model_variant: self
                .config
                .model_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("SenseNova-U1.6-8B-MoT")
                .to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smart_resize_and_calculate_image_size_cell_aligned() {
        let (w169, h169) = calculate_image_size(1024 * 1024, "16:9").unwrap();
        assert_eq!(w169 % 32, 0);
        assert_eq!(h169 % 32, 0);
        assert!(w169 > h169);

        let (w4k, h4k) = calculate_image_size(4096 * 4096, "1:1").unwrap();
        assert_eq!((w4k, h4k), (4096, 4096));

        let (sh, sw) = smart_resize(1080, 1920, 32, 1024 * 1024, 1024 * 1024).unwrap();
        assert_eq!(sh % 32, 0);
        assert_eq!(sw % 32, 0);
        assert!(sw > sh);
    }

    #[test]
    fn test_shifted_time_schedule_and_noise_scale() {
        let ts = build_shifted_timesteps(4, 3.0);
        assert_eq!(ts.len(), 5);
        assert!((ts[0] - 0.0).abs() < 1e-9);
        assert!((ts[4] - 1.0).abs() < 1e-9);
        // Shift > 1 concentrates more steps near noise (t closer to 0)
        assert!(ts[2] < 0.5);

        // 1024x1024 -> 32x32 = 1024 tokens, base=64 -> sqrt(1024/64) = 4.0
        let ns_1k = compute_noise_scale(1024, 1024, 16, 2, 64, 1.0, 16.0);
        assert!((ns_1k - 4.0).abs() < 1e-6);
        // 4096x4096 -> 128x128 = 16384 tokens -> sqrt(256) = 16.0 (exact clamp)
        let ns_4k = compute_noise_scale(4096, 4096, 16, 2, 64, 1.0, 16.0);
        assert!((ns_4k - 16.0).abs() < 1e-6);
    }

    #[test]
    fn test_edit_prompt_placeholder_normalization_and_expansion() {
        let p1 = normalize_edit_prompt_placeholders("Change the jacket to blue.", 1);
        assert_eq!(p1, "<image>\nChange the jacket to blue.");

        let p2 = normalize_edit_prompt_placeholders("Put person from Image-1 into Image-2.", 2);
        assert!(p2.starts_with("Image-1:<image>\nImage-2:<image>\n"));

        let expanded = expand_image_placeholders(&p1, &[3]);
        assert!(expanded.starts_with("<img><IMG_CONTEXT><IMG_CONTEXT><IMG_CONTEXT></img>\n"));
    }

    #[test]
    fn test_resolve_sensenova_variant_defaults() {
        let (ckpt, lora, steps, cfg) = resolve_sensenova_variant("sensenova-u1.6-8b-mot", Some("4step"));
        assert_eq!(ckpt, "SenseNova-U1.6-8B-MoT");
        assert_eq!(lora, Some("SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors"));
        assert_eq!(steps, 4);
        assert!((cfg - 1.0).abs() < 1e-9);

        let (ckpt_q, lora_q, steps_q, cfg_q) =
            resolve_sensenova_variant("sensenova-u1.6-int8-convrot", Some("8step"));
        assert_eq!(ckpt_q, "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors");
        assert_eq!(lora_q, Some("SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors"));
        assert_eq!(steps_q, 8);
        assert!((cfg_q - 1.0).abs() < 1e-9);
    }
}
