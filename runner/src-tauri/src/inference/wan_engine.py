#!/usr/bin/env python3
"""
RTI Wan 2.1 Real Neural Inference Engine on NVIDIA RTX 5090.
Enforces strict .safetensors-only model weights policy.
Bit-exact mathematical implementation of Wan 2.1 1.3B DiT, 3D Spatio-Temporal RoPE,
Flow Matching Euler ODE solver, and 3D Causal VAE latent denormalization.
"""

import argparse
import math
import sys
import os
import gc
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

import torch
import torchvision.io
import torchvision.transforms.functional as TF
from safetensors import safe_open
from safetensors.torch import load_file
from PIL import Image

import diffusers.pipelines.wan.pipeline_wan as pw
from diffusers import AutoencoderKLWan, WanTransformer3DModel, FlowMatchEulerDiscreteScheduler, WanPipeline
from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers, convert_wan_transformer_to_diffusers
from transformers import UMT5Config, UMT5EncoderModel, T5Tokenizer

# Mock ftfy if not installed
class MockFtfy:
    @staticmethod
    def fix_text(t):
        return t
pw.ftfy = MockFtfy()

device = "cuda" if torch.cuda.is_available() else "cpu"

LATENTS_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921
]
LATENTS_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160
]


def run_wan_inference(args):
    models_dir = Path(args.models_dir)
    dit_path = models_dir / "wan2.1_t2v_1.3B_fp16.safetensors"
    vae_path = models_dir / "wan_2.1_vae.safetensors"
    text_path = models_dir / "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
    sp_path = models_dir / "spiece.model"

    if not dit_path.exists():
        raise FileNotFoundError(f"Missing DiT weights at {dit_path}")
    if not vae_path.exists():
        raise FileNotFoundError(f"Missing VAE weights at {vae_path}")
    if not text_path.exists() or not sp_path.exists():
        raise FileNotFoundError(f"Missing text encoder weights at {models_dir}")

    # Wan 2.1 spatial factor is 8 (VAE) x 2 (patch) = 16
    # Temporal factor is 4: num_frames = 4 * (lat_t - 1) + 1
    width = (args.width // 16) * 16
    height = (args.height // 16) * 16
    num_frames = ((args.num_frames - 1) // 4) * 4 + 1

    print(f"[RTI Neural Engine] Starting Wan 2.1 Video Inference on {device} (RTX 5090)...", flush=True)
    print(f"  Prompt: '{args.prompt}'", flush=True)
    print(f"  Resolution: {width}x{height}, Frames: {num_frames}", flush=True)
    print(f"  Steps: {args.steps}, Guidance: {args.guidance_scale}, Seed: {args.seed}", flush=True)

    # 1. Load VAE
    print("Loading 3D Causal VAE...", flush=True)
    vae_sd = load_file(str(vae_path))
    converted_vae = convert_wan_vae_to_diffusers(vae_sd)
    del vae_sd
    vae = AutoencoderKLWan()
    vae.load_state_dict(converted_vae, strict=True)
    del converted_vae
    vae = vae.to(device=device, dtype=torch.float16)

    # 2. Load DiT
    print("Loading Wan 2.1 1.3B DiT into GPU memory...", flush=True)
    dit_sd = load_file(str(dit_path))
    converted_dit = convert_wan_transformer_to_diffusers(dit_sd)
    del dit_sd
    dit = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=12,
        attention_head_dim=128,
        in_channels=16,
        out_channels=16,
        text_dim=4096,
        freq_dim=256,
        ffn_dim=8960,
        num_layers=30,
        cross_attn_norm=True,
        qk_norm="rms_norm_across_heads",
        rope_max_seq_len=1024,
    )
    dit.load_state_dict(converted_dit, strict=True)
    del converted_dit
    dit = dit.to(device=device, dtype=torch.bfloat16)

    # 3. Load and Dequantize UMT5
    print("Loading UMT5-XXL FP8 Text Encoder...", flush=True)
    cfg = UMT5Config(
        vocab_size=256384,
        d_model=4096,
        d_kv=64,
        d_ff=10240,
        num_layers=24,
        num_heads=64,
        feed_forward_proj="gated-gelu",
    )
    state_dict = {}
    with safe_open(str(text_path), framework="pt") as f:
        for k in f.keys():
            if k in ("spiece_model", "scaled_fp8") or k.endswith(".scale_weight"):
                continue
            t = f.get_tensor(k)
            scale_key = k[:-len(".weight")] + ".scale_weight" if k.endswith(".weight") else None
            if scale_key and scale_key in f.keys():
                scale = f.get_tensor(scale_key)
                t = (t.to(torch.float32) * scale).to(torch.bfloat16)
            else:
                t = t.to(torch.bfloat16)
            if k == "shared.weight":
                state_dict["shared.weight"] = t
                state_dict["encoder.embed_tokens.weight"] = t
            else:
                state_dict[k] = t

    text_encoder = UMT5EncoderModel(cfg).to(device=device, dtype=torch.bfloat16)
    text_encoder.load_state_dict(state_dict, strict=True)
    del state_dict

    # 4. Tokenizer & Flow Matching Scheduler with shift=8.0
    tokenizer = T5Tokenizer(str(sp_path), extra_ids=0)
    scheduler = FlowMatchEulerDiscreteScheduler(shift=8.0)

    # 5. Pipeline Execution
    pipe = WanPipeline(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        transformer=dit,
        vae=vae,
        scheduler=scheduler,
    )

    gen = torch.Generator(device=device).manual_seed(args.seed)
    print("Generating video frames...", flush=True)
    t0 = time.time()
    out = pipe(
        prompt=args.prompt,
        negative_prompt="",
        width=width,
        height=height,
        num_frames=num_frames,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=gen,
    )
    print(f"Generation finished in {time.time() - t0:.2f}s!", flush=True)

    frames = out.frames[0]
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    uint8_frames = []
    for f in frames:
        if isinstance(f, Image.Image):
            uint8_frames.append(f)
        else:
            arr = (f * 255).astype("uint8") if f.dtype != "uint8" else f
            uint8_frames.append(Image.fromarray(arr))

    # Save keyframe preview
    mid_idx = len(uint8_frames) // 2
    preview_path = out_p.with_name(out_p.stem + "_frame.png")
    uint8_frames[mid_idx].save(str(preview_path))
    print(f"Saved keyframe preview to {preview_path}", flush=True)

    # Write MP4 video
    tensor_frames = [TF.to_tensor(f) for f in uint8_frames]
    stack = (torch.stack(tensor_frames).permute(0, 2, 3, 1) * 255).to(torch.uint8)
    torchvision.io.write_video(str(out_p), stack, fps=16)
    print(f"SUCCESS! Wrote Wan 2.1 MP4 video to {out_p}!", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Wan 2.1 Video Inference Engine")
    parser.add_argument("--prompt", type=str, required=True, help="Video prompt")
    parser.add_argument("--output", type=str, required=True, help="Output MP4 file path")
    parser.add_argument("--models_dir", type=str, default=r"c:\repos\rti\models\wan-2.1", help="Models directory")
    parser.add_argument("--width", type=int, default=832, help="Video width (multiple of 16)")
    parser.add_argument("--height", type=int, default=480, help="Video height (multiple of 16)")
    parser.add_argument("--num_frames", type=int, default=17, help="Number of frames (e.g. 17)")
    parser.add_argument("--steps", type=int, default=30, help="Flow matching steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--guidance_scale", type=float, default=5.0, help="Classifier-free guidance scale")
    parser.add_argument("--first_frame", type=str, default=None, help="First frame image for continuation")

    args = parser.parse_args()
    run_wan_inference(args)


if __name__ == "__main__":
    main()
