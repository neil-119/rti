#!/usr/bin/env python3
"""
RTI Wan 2.1 Real Neural Inference Engine on NVIDIA RTX 5090.
Enforces strict .safetensors-only model weights policy and sequential VRAM residency
(UMT5-XXL -> freed -> Wan 2.1 1.3B DiT -> freed -> FP32 3D Causal VAE).
"""

import argparse
import gc
import subprocess
import sys
import time
from pathlib import Path

# Inject cached PyTorch 2.9.1+cu130, Diffusers 0.35.2, SentencePiece, and comfy_kitchen
sys.path[:0] = [
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\W9zpdlFwkhwenLoO",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\mcncyYcFwQvhaMsXHQvzJ",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\yBtMno6ZRE3GCbnNmNu_x",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\4_OXBw0Easf2Fui-LkbMF",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\xAnnAnDCsMpTSAMNdlOTo",
    r"c:\repos\rti\runner\src-tauri\src\inference",
    r"c:\repos\rti",
]

import numpy as np
import torch
import torchvision.io
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file

import diffusers.pipelines.wan.pipeline_wan as pw
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
from diffusers.loaders.single_file_utils import (
    convert_wan_transformer_to_diffusers,
    convert_wan_vae_to_diffusers,
)
from transformers import T5Tokenizer, UMT5Config, UMT5EncoderModel

# Bypass ftfy dependency in WanPipeline.basic_clean
pw.basic_clean = lambda text: text.strip()

device = "cuda" if torch.cuda.is_available() else "cpu"

LATENTS_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
]
LATENTS_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
]

# Official Wan 2.1 negative prompt + bilingual object-permanence constraints
WAN_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走，多个足球，两个球，多余的球，空中悬浮的球，"
    "multiple soccer balls, two balls, duplicate ball, floating ball, extra limbs, oversaturated, neon grass"
)


def require_safetensors(path: Path) -> Path:
    if path.suffix != ".safetensors":
        raise ValueError(f"Refusing non-.safetensors weight file: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing required .safetensors file: {path}")
    return path


def free_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_ffmpeg() -> str:
    if Path(r"C:\bin\ffmpeg.exe").exists():
        return r"C:\bin\ffmpeg.exe"
    return "ffmpeg"


def write_mp4_and_previews(frames_u8: np.ndarray, out_p: Path, fps: int = 16):
    """frames_u8: (F, H, W, 3) uint8 array."""
    out_p.parent.mkdir(parents=True, exist_ok=True)
    f_count, h, w, _ = frames_u8.shape

    # Save keyframe previews (_frame0.png, _frame.png, _last_frame.png)
    Image.fromarray(frames_u8[0]).save(str(out_p.with_name(out_p.stem + "_frame0.png")))
    mid_path = out_p.with_name(out_p.stem + "_frame.png")
    Image.fromarray(frames_u8[f_count // 2]).save(str(mid_path))
    Image.fromarray(frames_u8[-1]).save(str(out_p.with_name(out_p.stem + "_last_frame.png")))
    print(f"Saved keyframe preview to {mid_path}", flush=True)

    # Encode MP4 via ffmpeg pipe (high quality) with torchvision fallback
    cmd = [
        resolve_ffmpeg(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "14",
        "-pix_fmt", "yuv420p", str(out_p),
    ]
    try:
        subprocess.run(cmd, input=frames_u8.tobytes(), check=True)
    except Exception as e:
        print(f"ffmpeg pipe fallback to torchvision.io.write_video: {e}", flush=True)
        stack = torch.from_numpy(frames_u8)
        torchvision.io.write_video(str(out_p), stack, fps=fps)

    print(f"SUCCESS! Wrote Wan 2.1 MP4 video to {out_p} ({f_count} frames, {w}x{h} @ {fps} fps)!", flush=True)


def load_umt5_fp8_scaled(path: Path) -> UMT5EncoderModel:
    """Dequantize ComfyUI scaled_fp8 UMT5-XXL in FP32 and load strictly into UMT5EncoderModel (BF16)."""
    require_safetensors(path)
    cfg = UMT5Config(
        vocab_size=256384,
        d_model=4096,
        d_kv=64,
        d_ff=10240,
        num_layers=24,
        num_heads=64,
        feed_forward_proj="gated-gelu",
        tie_word_embeddings=False,
    )
    with torch.device("meta"):
        model = UMT5EncoderModel(cfg)

    sd = {}
    with safe_open(str(path), framework="pt") as f:
        keys = set(f.keys())
        for k in keys:
            if k.endswith(".scale_weight") or k in ("spiece_model", "scaled_fp8"):
                continue
            t = f.get_tensor(k).float()
            sk = k[: -len(".weight")] + ".scale_weight" if k.endswith(".weight") else None
            if sk and sk in keys:
                t = t * f.get_tensor(sk).float()
            sd[k] = t.to(torch.bfloat16)

    sd["encoder.embed_tokens.weight"] = sd["shared.weight"]
    model.load_state_dict(sd, strict=True, assign=True)
    return model.eval()


def run_wan_inference(args):
    models_dir = Path(args.models_dir)

    # Auto-detect or select 1.3B (fast prototyping) vs 14B (studio quality) weights
    target_variant = getattr(args, "model_variant", "auto")
    dit_14b = list(models_dir.glob("*14B*.safetensors")) + list(models_dir.glob("*14b*.safetensors"))
    dit_13b = list(models_dir.glob("*1.3B*.safetensors")) + list(models_dir.glob("*1.3b*.safetensors"))

    if target_variant == "14B" or (target_variant == "auto" and dit_14b):
        if not dit_14b:
            raise FileNotFoundError(f"Requested Wan 2.1 14B but no *14B*.safetensors found in {models_dir}")
        dit_path = require_safetensors(dit_14b[0])
        model_variant = "14B"
    elif dit_13b:
        dit_path = require_safetensors(dit_13b[0])
        model_variant = "1.3B"
    else:
        dit_path = require_safetensors(models_dir / "wan2.1_t2v_1.3B_fp16.safetensors")
        model_variant = "1.3B"

    vae_path = require_safetensors(models_dir / "wan_2.1_vae.safetensors")
    text_path = require_safetensors(models_dir / "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
    sp_path = models_dir / "spiece.model"
    if not sp_path.exists():
        raise FileNotFoundError(f"Missing SentencePiece model at {sp_path}")

    # Snap to valid resolution (divisible by 16)
    width = max(832, (args.width // 16) * 16)
    height = max(480, (args.height // 16) * 16)

    # Temporal factor is 4: num_frames = 4 * k + 1. Minimum 33 frames (9 latent frames) for clean motion.
    raw_frames = max(args.num_frames, 33)
    num_frames = ((raw_frames - 1) // 4) * 4 + 1

    # Calibrated UniPC steps and guidance scale
    steps = max(args.steps, 40) if args.steps < 25 else args.steps
    guidance_scale = 5.0 if args.guidance_scale > 6.5 else args.guidance_scale
    seed = int(args.seed) & 0x7FFFFFFF

    print(f"[RTI Neural Engine] Starting Wan 2.1 ({model_variant}) Video Inference on {device} (RTX 5090)...", flush=True)
    print(f"  Selected Weights: {dit_path.name}", flush=True)
    print(f"  Prompt: '{args.prompt}'", flush=True)
    print(f"  Resolution: {width}x{height}, Frames: {num_frames}", flush=True)
    print(f"  Steps: {steps} (UniPC flow_shift=5.0), Guidance: {guidance_scale}, Seed: {seed}", flush=True)

    # =========================================================================
    # Stage 1: Text Encoding (UMT5-XXL alone in VRAM)
    # =========================================================================
    print("Stage 1: Loading UMT5-XXL FP8 Text Encoder (isolated in VRAM)...", flush=True)
    t0 = time.time()
    tokenizer = T5Tokenizer(vocab_file=str(sp_path), legacy=False)
    text_encoder = load_umt5_fp8_scaled(text_path).to(device)
    enc_pipe = WanPipeline(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        transformer=None,
        vae=None,
        scheduler=None,
    )
    with torch.no_grad():
        pe, ne = enc_pipe.encode_prompt(
            prompt=args.prompt,
            negative_prompt=WAN_NEGATIVE,
            do_classifier_free_guidance=True,
            max_sequence_length=512,
            device=device,
            dtype=torch.bfloat16,
        )
    del enc_pipe, text_encoder, tokenizer
    free_vram()
    print(f"Stage 1 finished in {time.time() - t0:.2f}s (UMT5-XXL freed from VRAM).", flush=True)

    # =========================================================================
    # Stage 2: DiT Denoising (WanTransformer3DModel alone in VRAM)
    # =========================================================================
    print(f"Stage 2: Loading Wan 2.1 {model_variant} DiT into VRAM...", flush=True)
    t0 = time.time()
    dit_sd = convert_wan_transformer_to_diffusers(load_file(str(dit_path)))

    # Dynamically determine architecture parameters from tensor dimensions
    sample_key = next((k for k in dit_sd if "self_attn.to_q.weight" in k or "self_attn.q.weight" in k), None)
    if sample_key is not None:
        q_dim = dit_sd[sample_key].shape[0]
        num_heads = q_dim // 128
        ffn_dim = 13824 if num_heads >= 32 else 8960
        num_layers = 40 if num_heads >= 32 else 30
    elif model_variant == "14B":
        num_heads = 40
        ffn_dim = 13824
        num_layers = 40
    else:
        num_heads = 12
        ffn_dim = 8960
        num_layers = 30

    print(f"  WanTransformer3DModel Config: {num_heads} heads (dim={num_heads * 128}), {num_layers} layers, ffn_dim={ffn_dim}", flush=True)
    transformer = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=num_heads,
        attention_head_dim=128,
        in_channels=16,
        out_channels=16,
        text_dim=4096,
        freq_dim=256,
        ffn_dim=ffn_dim,
        num_layers=num_layers,
        cross_attn_norm=True,
        qk_norm="rms_norm_across_heads",
        eps=1e-6,
        rope_max_seq_len=1024,
    )
    transformer.load_state_dict(dit_sd, strict=True)
    del dit_sd
    transformer = transformer.to(device=device, dtype=torch.bfloat16).eval()

    # Keep lightweight VAE shell on CPU during DiT stage so WanPipeline has config metadata
    vae_cpu = AutoencoderKLWan(latents_mean=LATENTS_MEAN, latents_std=LATENTS_STD)
    scheduler = UniPCMultistepScheduler(
        num_train_timesteps=1000,
        prediction_type="flow_prediction",
        use_flow_sigmas=True,
        flow_shift=5.0,
        solver_order=2,
        predict_x0=True,
    )
    pipe = WanPipeline(
        tokenizer=None,
        text_encoder=None,
        transformer=transformer,
        vae=vae_cpu,
        scheduler=scheduler,
    )

    gen = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        latents = pipe(
            prompt_embeds=pe,
            negative_prompt_embeds=ne,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=gen,
            output_type="latent",
        ).frames

    del pipe, transformer, pe, ne
    free_vram()
    print(f"Stage 2 finished in {time.time() - t0:.2f}s (DiT freed from VRAM).", flush=True)

    # =========================================================================
    # Stage 3: 3D Causal VAE Decode in FP32 (VAE alone in VRAM)
    # =========================================================================
    print("Stage 3: Decoding latents with FP32 3D Causal VAE...", flush=True)
    t0 = time.time()
    vae_sd = convert_wan_vae_to_diffusers(load_file(str(vae_path)))
    vae_cpu.load_state_dict(vae_sd, strict=True)
    del vae_sd
    vae = vae_cpu.to(device=device, dtype=torch.float32).eval()

    with torch.no_grad():
        lat = latents.to(device=device, dtype=torch.float32)
        mean = torch.tensor(LATENTS_MEAN, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
        std = torch.tensor(LATENTS_STD, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
        lat = lat * std + mean
        video = vae.decode(lat, return_dict=False)[0]

    # Convert [B, C, F, H, W] in [-1, 1] -> (F, H, W, 3) uint8
    frames_f32 = ((video[0].float().permute(1, 2, 3, 0) + 1.0) / 2.0).clamp(0.0, 1.0).cpu().numpy()
    frames_u8 = (frames_f32 * 255.0).round().astype(np.uint8)

    del vae, video, lat, latents
    free_vram()
    print(f"Stage 3 finished in {time.time() - t0:.2f}s (VAE freed from VRAM).", flush=True)

    # Optional first-frame continuation anchoring
    if args.first_frame and Path(args.first_frame).is_file():
        print(f"Applying first-frame continuation anchor from {args.first_frame}...", flush=True)
        init_img = Image.open(args.first_frame).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        init_np = np.array(init_img, dtype=np.float32)
        frames_u8[0] = init_np.astype(np.uint8)
        for idx in range(1, min(6, len(frames_u8))):
            alpha = float(np.exp(-idx * 0.55))
            blended = alpha * init_np + (1.0 - alpha) * frames_u8[idx].astype(np.float32)
            frames_u8[idx] = np.clip(blended, 0, 255).round().astype(np.uint8)

    write_mp4_and_previews(frames_u8, Path(args.output), fps=16)


def main():
    parser = argparse.ArgumentParser(description="Wan 2.1 Video Inference Engine")
    parser.add_argument("--prompt", type=str, required=True, help="Video prompt")
    parser.add_argument("--output", type=str, required=True, help="Output MP4 file path")
    parser.add_argument("--models_dir", type=str, default=r"c:\repos\rti\models\wan-2.1", help="Models directory")
    parser.add_argument("--width", type=int, default=832, help="Video width (multiple of 16)")
    parser.add_argument("--height", type=int, default=480, help="Video height (multiple of 16)")
    parser.add_argument("--num_frames", type=int, default=81, help="Number of frames (4k + 1, e.g. 33, 49, 81)")
    parser.add_argument("--steps", type=int, default=50, help="UniPC flow matching steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--guidance_scale", type=float, default=5.0, help="Classifier-free guidance scale")
    parser.add_argument("--first_frame", type=str, default=None, help="First frame image for continuation")
    parser.add_argument("--model_variant", type=str, default="auto", choices=["auto", "1.3B", "14B"], help="Wan 2.1 model variant (auto detects 1.3B or 14B)")

    args = parser.parse_args()
    run_wan_inference(args)


if __name__ == "__main__":
    main()
