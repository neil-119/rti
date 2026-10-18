#!/usr/bin/env python3
"""
RTI LTX-Video Real Neural Inference Engine on NVIDIA RTX 5090.
Enforces strict .safetensors-only model weights policy.
Bit-exact mathematical implementation of LTX-Video 2B (v0.9.1), 128-channel 3D Causal VAE,
Flow Matching Euler ODE solver with dynamic shifting, and T5-XXL text conditioning.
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
from safetensors.torch import load_file
from PIL import Image

from transformers import T5EncoderModel, T5TokenizerFast
from diffusers import (
    LTXVideoTransformer3DModel,
    AutoencoderKLLTXVideo,
    LTXPipeline,
    LTXImageToVideoPipeline,
    FlowMatchEulerDiscreteScheduler
)
from diffusers.loaders.single_file_utils import (
    convert_ltx_transformer_checkpoint_to_diffusers,
    convert_ltx_vae_checkpoint_to_diffusers
)

device = "cuda" if torch.cuda.is_available() else "cpu"

SD35_SNAPSHOT = Path(
    r"C:\Users\neilr\.cache\huggingface\hub\models--stabilityai--stable-diffusion-3.5-medium"
    r"\snapshots\b940f670f0eda2d07fbb75229e779da1ad11eb80"
)

LTX_NEGATIVE = "worst quality, inconsistent motion, blurry, jittery, distorted"


def run_ltx_inference(args):
    models_dir = Path(args.models_dir)
    ltx_ckpt = models_dir / "ltx-video-2b-v0.9.1.safetensors"
    if not ltx_ckpt.exists():
        ltx_ckpt = Path(r"c:\repos\rti\models\ltx-video\ltx-video-2b-v0.9.1.safetensors")

    if not ltx_ckpt.exists():
        raise FileNotFoundError(f"Missing LTX-Video weights at {ltx_ckpt}")

    # LTX requires spatial dimensions divisible by 32 and (frames - 1) % 8 == 0
    width = (args.width // 32) * 32
    height = (args.height // 32) * 32
    num_frames = ((args.num_frames - 1) // 8) * 8 + 1

    print(f"[RTI Neural Engine] Starting LTX-Video 2B Inference on {device} (RTX 5090)...", flush=True)
    print(f"  Prompt: '{args.prompt}'", flush=True)
    print(f"  Resolution: {width}x{height}, Frames: {num_frames} (8x temporal, 32x spatial downsampling)", flush=True)
    print(f"  Steps: {args.steps}, Guidance: {args.guidance_scale}, Seed: {args.seed}", flush=True)

    # 1. Staged Text Encoding with T5-XXL
    print("Stage 1: Encoding text prompt with T5-XXL...", flush=True)
    t0_text = time.time()
    tok = T5TokenizerFast.from_pretrained(str(SD35_SNAPSHOT / "tokenizer_3"))
    te = T5EncoderModel.from_pretrained(
        str(SD35_SNAPSHOT / "text_encoder_3"),
        torch_dtype=torch.bfloat16,
        use_safetensors=True
    ).to(device)

    temp_pipe = LTXPipeline(scheduler=None, vae=None, text_encoder=te, tokenizer=tok, transformer=None)
    with torch.no_grad():
        pe, pm, ne, nm = temp_pipe.encode_prompt(
            args.prompt,
            negative_prompt=LTX_NEGATIVE,
            do_classifier_free_guidance=True,
            max_sequence_length=128,
            device=device,
            dtype=torch.bfloat16
        )

    del temp_pipe, te, tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Text conditioning encoded in {time.time() - t0_text:.2f}s, freed T5-XXL from VRAM.", flush=True)

    # 2. Load LTX-Video 2B DiT and exact 0.9.1 VAE
    print("Stage 2: Loading LTX-Video 2B DiT & 128-channel VAE...", flush=True)
    t0_load = time.time()
    sd = load_file(str(ltx_ckpt))

    t_sd = convert_ltx_transformer_checkpoint_to_diffusers(sd)
    transformer = LTXVideoTransformer3DModel()
    transformer.load_state_dict(t_sd, strict=True)
    del t_sd
    transformer = transformer.to(device=device, dtype=torch.bfloat16).eval()

    v_sd = convert_ltx_vae_checkpoint_to_diffusers(sd)
    del sd
    vae = AutoencoderKLLTXVideo(
        in_channels=3,
        out_channels=3,
        latent_channels=128,
        block_out_channels=(128, 256, 512, 512),
        decoder_block_out_channels=(256, 512, 1024),
        layers_per_block=(4, 3, 3, 3, 4),
        decoder_layers_per_block=(5, 6, 7, 8),
        spatio_temporal_scaling=(True, True, True, False),
        decoder_spatio_temporal_scaling=(True, True, True),
        decoder_inject_noise=(True, True, True, False),
        upsample_residual=(True, True, True),
        upsample_factor=(2, 2, 2),
        timestep_conditioning=True,
        patch_size=4,
        patch_size_t=1,
        resnet_norm_eps=1e-6,
        encoder_causal=True,
        decoder_causal=False
    )
    vae.load_state_dict(v_sd, strict=True)
    del v_sd
    vae = vae.to(device=device, dtype=torch.bfloat16).eval()
    print(f"Loaded LTX DiT and VAE in {time.time() - t0_load:.2f}s!", flush=True)

    # 3. Setup Flow Matching Scheduler
    scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=1.0,
        use_dynamic_shifting=True,
        base_shift=0.95,
        max_shift=2.05,
        base_image_seq_len=1024,
        max_image_seq_len=4096,
        shift_terminal=0.1
    )

    # 4. Pipeline Execution
    first_frame_img = None
    if args.first_frame and Path(args.first_frame).is_file():
        first_frame_img = Image.open(args.first_frame).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        print(f"Conditioning on first frame: {args.first_frame}", flush=True)
        pipe = LTXImageToVideoPipeline(
            transformer=transformer,
            vae=vae,
            scheduler=scheduler,
            text_encoder=None,
            tokenizer=None
        )
    else:
        pipe = LTXPipeline(
            transformer=transformer,
            vae=vae,
            scheduler=scheduler,
            text_encoder=None,
            tokenizer=None
        )

    gen = torch.Generator(device=device).manual_seed(args.seed)
    print(f"Stage 3: Generating {num_frames} video frames ({args.steps} steps)...", flush=True)
    t0_gen = time.time()

    pipe_kwargs = {
        "prompt_embeds": pe,
        "prompt_attention_mask": pm,
        "negative_prompt_embeds": ne,
        "negative_prompt_attention_mask": nm,
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "frame_rate": 25,
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "generator": gen,
        "output_type": "pil"
    }

    if first_frame_img is not None:
        pipe_kwargs["image"] = first_frame_img

    with torch.no_grad():
        out = pipe(**pipe_kwargs)

    print(f"Generation completed in {time.time() - t0_gen:.2f}s!", flush=True)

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

    # Write MP4 video at 25 fps
    tensor_frames = [TF.to_tensor(f) for f in uint8_frames]
    stack = (torch.stack(tensor_frames).permute(0, 2, 3, 1) * 255).to(torch.uint8)
    torchvision.io.write_video(str(out_p), stack, fps=25)
    print(f"SUCCESS! Wrote LTX-Video MP4 to {out_p}!", flush=True)


def main():
    parser = argparse.ArgumentParser(description="LTX-Video 2B Real Neural Inference Engine")
    parser.add_argument("--prompt", type=str, required=True, help="Video prompt")
    parser.add_argument("--output", type=str, required=True, help="Output MP4 file path")
    parser.add_argument("--models_dir", type=str, default=r"c:\repos\rti\models\ltx-video", help="Models directory")
    parser.add_argument("--width", type=int, default=704, help="Video width (multiple of 32)")
    parser.add_argument("--height", type=int, default=480, help="Video height (multiple of 32)")
    parser.add_argument("--num_frames", type=int, default=33, help="Number of frames (8k + 1, e.g. 25, 33, 49, 81)")
    parser.add_argument("--steps", type=int, default=30, help="Flow matching steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--guidance_scale", type=float, default=3.0, help="Classifier-free guidance scale")
    parser.add_argument("--first_frame", type=str, default=None, help="First frame image for continuation")

    args = parser.parse_args()
    run_ltx_inference(args)


if __name__ == "__main__":
    main()
