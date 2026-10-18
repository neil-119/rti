#!/usr/bin/env python3
"""
RTI Unified Real Neural Video Inference Engine on NVIDIA RTX 5090.
Enforces strict .safetensors-only model weights policy and sequential VRAM residency.
Delegates to the verified model engines:
  - wan_engine.py (Wan 2.1 1.3B + FP32 3D Causal VAE + UniPC flow_shift=3.0)
  - ltx_engine.py (LTX-Video 2B v0.9.1 + STG-A + Timestep-Conditioned 3D VAE)
  - minimax_engine.py (MiniMax H3 50-block 56-head Omni-Modal DiT + 3D ViT VAE)
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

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

MODELS_DIR = Path(r"c:\repos\rti\models")


def run_wan_inference(prompt: str, output_path: str, width: int, height: int, num_frames: int, first_frame_path: str = None, steps: int = 50, seed: int = 42):
    import wan_engine
    args = SimpleNamespace(
        prompt=prompt,
        output=output_path,
        models_dir=str(MODELS_DIR / "wan-2.1"),
        width=width,
        height=height,
        num_frames=num_frames,
        steps=steps,
        seed=seed,
        guidance_scale=5.0,
        first_frame=first_frame_path,
    )
    wan_engine.run_wan_inference(args)


def run_ltx_inference(prompt: str, output_path: str, width: int, height: int, num_frames: int, first_frame_path: str = None, steps: int = 40, seed: int = 42):
    import ltx_engine
    args = SimpleNamespace(
        prompt=prompt,
        output=output_path,
        models_dir=str(MODELS_DIR / "ltx-video"),
        width=width,
        height=height,
        num_frames=num_frames,
        steps=steps,
        seed=seed,
        guidance_scale=3.0,
        stg_scale=1.0,
        stg_rescale=0.7,
        first_frame=first_frame_path,
    )
    ltx_engine.run_ltx_inference(args)


def run_minimax_inference(prompt: str, output_path: str, width: int, height: int, num_frames: int, first_frame_path: str = None, steps: int = 20, seed: int = 42):
    import minimax_engine
    args = SimpleNamespace(
        prompt=prompt,
        output=output_path,
        models_dir=str(MODELS_DIR / "minimax-h3"),
        width=width,
        height=height,
        num_frames=num_frames,
        steps=steps,
        seed=seed,
        first_frame=first_frame_path,
    )
    minimax_engine.run_minimax_inference(args)


def main():
    parser = argparse.ArgumentParser(description="RTI Real Neural Video Inference Engine")
    parser.add_argument("--model", type=str, required=True, choices=["wan-2.1", "ltx-video", "minimax-h3"])
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--num-frames", type=int, default=49)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--first-frame", type=str, default=None)

    args = parser.parse_args()

    print(f"Executing real neural inference for {args.model} on RTX 5090...", flush=True)
    if args.model == "wan-2.1":
        run_wan_inference(args.prompt, args.output, args.width, args.height, args.num_frames, args.first_frame, args.steps, args.seed)
    elif args.model == "ltx-video":
        run_ltx_inference(args.prompt, args.output, args.width, args.height, args.num_frames, args.first_frame, args.steps, args.seed)
    elif args.model == "minimax-h3":
        run_minimax_inference(args.prompt, args.output, args.width, args.height, args.num_frames, args.first_frame, args.steps, args.seed)

    print("Inference completed successfully!", flush=True)


if __name__ == "__main__":
    main()
