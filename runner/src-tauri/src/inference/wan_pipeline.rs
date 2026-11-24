//! Pure Rust Candle end-to-end inference pipeline for Wan 2.1 (1.3B DiT + UMT5 + 3D Causal VAE).
//! Strictly loads weights from SafeTensors format. Zero Python dependencies.

use std::path::Path;
use std::time::Instant;
use candle_core::{DType, Device, Result as CandleResult, Tensor};
use super::wan_dit::WanDiT;
use super::wan_t5::WanT5Encoder;
use super::wan_tokenizer::WanTokenizer;
use super::wan_vae::WanVaeDecoder;
use super::GenerationResult;

pub struct Wan2_1RealPipeline {
    tokenizer: WanTokenizer,
    t5: WanT5Encoder,
    dit: WanDiT,
    vae: WanVaeDecoder,
    device: Device,
    dtype: DType,
}

impl Wan2_1RealPipeline {
    /// Loads all Wan 2.1 model components from `model_dir`
    pub fn load<P: AsRef<Path>>(model_dir: P, device: &Device, dtype: DType) -> CandleResult<Self> {
        let dir = model_dir.as_ref();
        let sp_path = dir.join("spiece.model");
        let t5_path = dir.join("umt5_xxl_fp8_e4m3fn_scaled.safetensors");
        let dit_path = dir.join("wan2.1_t2v_1.3B_fp16.safetensors");
        let vae_path = dir.join("wan_2.1_vae.safetensors");

        println!("[Wan 2.1 Pipeline] Loading SentencePiece tokenizer from {:?}", sp_path);
        let tokenizer = WanTokenizer::load(&sp_path)
            .map_err(|e| candle_core::Error::Msg(format!("Tokenizer error: {}", e)))?;

        println!("[Wan 2.1 Pipeline] Initializing UMT5 XXL Encoder from {:?}", t5_path);
        let t5 = WanT5Encoder::new(&t5_path, device, dtype);

        println!("[Wan 2.1 Pipeline] Initializing Wan 2.1 1.3B DiT from {:?}", dit_path);
        let dit = WanDiT::new(&dit_path, device, dtype);

        println!("[Wan 2.1 Pipeline] Loading 3D Causal Video VAE from {:?}", vae_path);
        let vae = WanVaeDecoder::load_from_safetensors(&vae_path, device)?;

        Ok(Self {
            tokenizer,
            t5,
            dit,
            vae,
            device: device.clone(),
            dtype,
        })
    }

    /// Generates video from text prompt using Flow-Matching Euler sampling
    pub fn generate(
        &self,
        prompt: &str,
        negative_prompt: Option<&str>,
        width: usize,
        height: usize,
        num_frames: usize,
        steps: usize,
        guidance_scale: f64,
        seed: u64,
        output_mp4: &Path,
    ) -> CandleResult<GenerationResult> {
        let t0 = Instant::now();

        // 1. Tokenize prompt & negative prompt
        println!("[Wan 2.1 Pipeline] Encoding text prompt: {:?}...", prompt);
        let token_ids = self.tokenizer.encode(prompt, 512);
        println!("[Wan 2.1 Pipeline] Prompt token count: {}", token_ids.len());
        let text_cond = self.t5.encode(&token_ids)?; // [1, seq_len, 4096]
        let tc_f32 = text_cond.to_dtype(DType::F32)?;
        println!(
            "[Wan 2.1 Pipeline] Text cond stats: mean={:.4}, min={:.4}, max={:.4}",
            tc_f32.flatten_all()?.mean(0)?.to_vec0::<f32>()?,
            tc_f32.flatten_all()?.min(0)?.to_vec0::<f32>()?,
            tc_f32.flatten_all()?.max(0)?.to_vec0::<f32>()?
        );

        let uncond_ids = self.tokenizer.encode(negative_prompt.unwrap_or(""), 512);
        println!("[Wan 2.1 Pipeline] Negative prompt token count: {}", uncond_ids.len());
        let text_uncond = if guidance_scale > 1.0 {
            Some(self.t5.encode(&uncond_ids)?)
        } else {
            None
        };

        // 2. Compute latent dimensions
        // Wan 2.1 VAE downsamples: 8x spatial, 4x temporal
        // Patch size: 2x2 spatial, 1x temporal -> lat_h and lat_w must be even
        let lat_h = ((height / 8) / 2) * 2;
        let lat_w = ((width / 8) / 2) * 2;
        let lat_t = (num_frames + 3) / 4;
        let actual_frames = lat_t * 4;

        println!(
            "[Wan 2.1 Pipeline] Latents shape: [1, 16, {}, {}, {}] -> Target Video: {}x{}, {} frames",
            lat_t, lat_h, lat_w, lat_w * 8, lat_h * 8, actual_frames
        );

        // 3. Initialize flow-matching noise x_1 ~ N(0, I)
        let total_lat_elements = 1 * 16 * lat_t * lat_h * lat_w;
        let mut rng_state = seed ^ 0x9e3779b97f4a7c15;
        let mut noise_vec = Vec::with_capacity(total_lat_elements);
        for _ in 0..total_lat_elements {
            // Box-Muller transform for standard Gaussian
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u1 = ((rng_state >> 32) as f32 + 1.0) / 4294967297.0;
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u2 = ((rng_state >> 32) as f32 + 1.0) / 4294967297.0;
            let z0 = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            noise_vec.push(z0);
        }

        let mut x = Tensor::from_vec(
            noise_vec,
            (1, 16, lat_t, lat_h, lat_w),
            &self.device,
        )?
        .to_dtype(self.dtype)?;

        // 4. Flow-matching Euler integration loop with non-linear time shift (s = 5.0)
        let num_steps = steps.max(1);
        let s = 5.0f32; // shift parameter for Wan 2.1 1.3B
        let mut sigmas = Vec::with_capacity(num_steps + 1);
        for i in 0..=num_steps {
            let linear_sigma = 1.0f32 - (i as f32) / (num_steps as f32);
            let shifted_sigma = (s * linear_sigma) / (1.0 + (s - 1.0) * linear_sigma);
            sigmas.push(shifted_sigma);
        }

        println!(
            "[Wan 2.1 Pipeline] Starting Flow-Matching integration ({} steps, CFG={:.1}, shift={:.1})...",
            num_steps, guidance_scale, s
        );

        for step in 0..num_steps {
            let current_sigma = sigmas[step];
            let next_sigma = sigmas[step + 1];
            let dt = current_sigma - next_sigma;

            let t_tensor = Tensor::from_vec(vec![current_sigma], (1, 1), &self.device)?.to_dtype(self.dtype)?;

            let t_step_start = Instant::now();

            // Conditional velocity
            let v_cond = self.dit.forward(&x, &t_tensor, &text_cond)?;

            let v = if let Some(ref uncond) = text_uncond {
                let v_uncond = self.dit.forward(&x, &t_tensor, uncond)?;
                let diff = (v_cond - &v_uncond)?;
                let cfg_term = (diff * guidance_scale)?;
                (v_uncond + cfg_term)?
            } else {
                v_cond
            };

            // Euler update from noise (t=1) to data (t=0):
            // In flow matching: dx/dt = v = (x_1 - x_0), so x_{next} = x - dt * v where dt = current_sigma - next_sigma > 0
            let delta = (v * (dt as f64))?;
            x = (x - delta)?;

            let x_f32_dbg = x.to_dtype(DType::F32)?;
            let x_mean = x_f32_dbg.flatten_all()?.mean(0)?.to_vec0::<f32>()?;
            let x_sqr = x_f32_dbg.sqr()?.flatten_all()?.mean(0)?.to_vec0::<f32>()?;
            let x_std = (x_sqr - x_mean * x_mean).max(0.0).sqrt();

            println!(
                "  Step {}/{} (sigma={:.3} -> {:.3}, dt={:.3}, lat_mean={:.3}, lat_std={:.3}) completed in {:.2?}",
                step + 1, num_steps, current_sigma, next_sigma, dt, x_mean, x_std, t_step_start.elapsed()
            );
        }

        // 5. Decode latents with 3D Causal Video VAE
        println!("[Wan 2.1 Pipeline] Denoising complete! Latents shape: {:?}", x.shape());
        let x_f32 = x.to_dtype(DType::F32)?;
        for t_idx in 0..lat_t {
            let slice = x_f32.narrow(2, t_idx, 1)?;
            let s_min = slice.flatten_all()?.min(0)?.to_vec0::<f32>()?;
            let s_max = slice.flatten_all()?.max(0)?.to_vec0::<f32>()?;
            let s_mean = slice.flatten_all()?.mean(0)?.to_vec0::<f32>()?;
            let s_std = (slice.sqr()?.flatten_all()?.mean(0)?.to_vec0::<f32>()? - s_mean * s_mean).max(0.0).sqrt();
            println!("  Latent slice t={}: min={:.3}, max={:.3}, mean={:.3}, std={:.3}", t_idx, s_min, s_max, s_mean, s_std);
        }

        println!("[Wan 2.1 Pipeline] Decoding latents via 3D Causal VAE...");
        let vae_start = Instant::now();
        let video = self.vae.decode(&x_f32)?;
        println!("  VAE decode completed in {:.2?}", vae_start.elapsed());
        for f_idx in 0..video.dim(2)? {
            let f_slice = video.narrow(2, f_idx, 1)?;
            let f_min = f_slice.flatten_all()?.min(0)?.to_vec0::<f32>()?;
            let f_max = f_slice.flatten_all()?.max(0)?.to_vec0::<f32>()?;
            let f_mean = f_slice.flatten_all()?.mean(0)?.to_vec0::<f32>()?;
            let f_std = (f_slice.sqr()?.flatten_all()?.mean(0)?.to_vec0::<f32>()? - f_mean * f_mean).max(0.0).sqrt();
            println!("  Decoded video frame {}: min={:.3}, max={:.3}, mean={:.3}, std={:.3}", f_idx, f_min, f_max, f_mean, f_std);
        }

        // 6. Convert video to raw RGB24 bytes and write MP4 via FFmpeg
        let rgb_bytes = WanVaeDecoder::tensor_to_rgb24_bytes(&video)?;
        let width_out = lat_w * 8;
        let height_out = lat_h * 8;
        let size_arg = format!("{}x{}", width_out, height_out);

        let ffmpeg_bin = if Path::new(r"C:\bin\ffmpeg.exe").exists() {
            r"C:\bin\ffmpeg.exe"
        } else {
            "ffmpeg"
        };

        if let Some(parent) = output_mp4.parent() {
            let _ = std::fs::create_dir_all(parent);
        }

        let mut child = std::process::Command::new(ffmpeg_bin)
            .args(&[
                "-y",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-s", &size_arg,
                "-pix_fmt", "rgb24",
                "-r", "16",
                "-i", "-",
                "-c:v", "libx264",
                "-crf", "16",
                "-pix_fmt", "yuv420p",
                output_mp4.to_str().unwrap_or("output.mp4"),
            ])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| candle_core::Error::Msg(format!("FFmpeg spawn error: {}", e)))?;

        {
            use std::io::Write;
            let mut stdin = child.stdin.take().unwrap();
            stdin.write_all(&rgb_bytes)
                .map_err(|e| candle_core::Error::Msg(format!("FFmpeg write error: {}", e)))?;
        }
        let _ = child.wait_with_output();

        println!(
            "[Wan 2.1 Pipeline] SUCCESS! Video written to {:?} (Total elapsed: {:.2?})",
            output_mp4, t0.elapsed()
        );

        Ok(GenerationResult {
            model_id: "wan-2.1".to_string(),
            asset_filename: output_mp4
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("output.mp4")
                .to_string(),
            width: width_out,
            height: height_out,
            duration_seconds: (actual_frames as f64) / 16.0,
            format: "mp4".to_string(),
            prompt: prompt.to_string(),
            latent_tail_filename: None,
        })
    }
}
