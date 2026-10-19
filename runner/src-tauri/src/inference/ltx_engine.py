#!/usr/bin/env python3
"""
RTI LTX-Video Real Neural Inference Engine on NVIDIA RTX 5090.
Enforces strict .safetensors-only model weights policy and 3-stage sequential VRAM residency
(T5-XXL -> freed -> LTX-Video 2B DiT with Multi-Block STG -> freed -> FP32 Timestep-Conditioned 3D VAE).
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
from safetensors.torch import load_file
from transformers import T5EncoderModel, T5TokenizerFast

from diffusers import (
    AutoencoderKLLTXVideo,
    FlowMatchEulerDiscreteScheduler,
    LTXPipeline,
    LTXVideoTransformer3DModel,
)
from diffusers.loaders.single_file_utils import (
    convert_ltx_transformer_checkpoint_to_diffusers,
    convert_ltx_vae_checkpoint_to_diffusers,
)
from diffusers.pipelines.ltx.pipeline_ltx import calculate_shift, retrieve_timesteps
from diffusers.utils.torch_utils import randn_tensor

device = "cuda" if torch.cuda.is_available() else "cpu"

SD35_SNAPSHOT = Path(
    r"C:\Users\neilr\.cache\huggingface\hub\models--stabilityai--stable-diffusion-3.5-medium"
    r"\snapshots\b940f670f0eda2d07fbb75229e779da1ad11eb80"
)

LTX_NEGATIVE = (
    "worst quality, inconsistent motion, blurry, jittery, distorted, deformed body, "
    "extra limbs, extra legs, extra arms, fused legs, mutated hands, bad anatomy, "
    "warped face, melted face, duplicate people, multiple soccer balls, clone, "
    "amateur, low resolution, compression artifacts, watermark, text"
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


def enrich_ltx_prompt(prompt: str) -> str:
    """LTX-Video 2B v0.9.1 was trained on dense multi-sentence descriptive captions (up to 256 tokens).
    Short prompts (<40 words) leave T5 embeddings mostly padded and under-constrain spatial layout,
    causing duplicate subjects and limb ambiguity. Enrich concise prompts with single-subject framing
    and anatomical/camera detail while preserving the user's exact scene."""
    words = prompt.strip().split()
    if len(words) >= 45:
        return prompt.strip()
    base = prompt.strip().rstrip(".")
    return (
        f"{base}. Medium full-body tracking shot of a single subject in clear focus at the center of the frame, "
        f"natural human proportions, well-defined face and articulated limbs, fluid coherent biomechanics, "
        f"captured on a 50mm cinema lens at 25fps, sharp foreground detail, natural depth of field, "
        f"warm golden hour sunlight casting soft realistic shadows."
    )


def write_mp4_and_previews(frames_u8: np.ndarray, out_p: Path, fps: int = 25):
    """frames_u8: (F, H, W, 3) uint8 array."""
    out_p.parent.mkdir(parents=True, exist_ok=True)
    f_count, h, w, _ = frames_u8.shape

    Image.fromarray(frames_u8[0]).save(str(out_p.with_name(out_p.stem + "_frame0.png")))
    mid_path = out_p.with_name(out_p.stem + "_frame.png")
    Image.fromarray(frames_u8[f_count // 2]).save(str(mid_path))
    Image.fromarray(frames_u8[-1]).save(str(out_p.with_name(out_p.stem + "_last_frame.png")))
    print(f"Saved keyframe preview to {mid_path}", flush=True)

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

    print(f"SUCCESS! Wrote LTX-Video MP4 to {out_p} ({f_count} frames, {w}x{h} @ {fps} fps)!", flush=True)


class STGHook:
    """Skip-Layer / Spatio-Temporal Guidance (STG) hook for LTX-Video 2B.
    Matches Lightricks' official skip_block_list / ComfyUI SkipLayerGuidance:
    On the perturbed batch slice (-n:), zeroes the self-attention output so the
    residual connection `hidden_states + gate_msa * attn1_out` cleanly skips
    spatio-temporal self-attention without injecting un-mixed value projections.
    """

    def __init__(self, attn_modules):
        self.active = False
        self.n = 1
        self.handles = [
            m.register_forward_hook(self._hook) for m in attn_modules
        ]

    def _hook(self, module, args, output):
        if not self.active:
            return output
        if isinstance(output, tuple):
            out0 = output[0].clone()
            out0[-self.n:] = 0
            return (out0,) + output[1:]
        out = output.clone()
        out[-self.n:] = 0
        return out

    def remove(self):
        for h in self.handles:
            h.remove()


def build_ltx_vae() -> AutoencoderKLLTXVideo:
    return AutoencoderKLLTXVideo(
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
        decoder_causal=False,
    )


def run_ltx_inference(args):
    models_dir = Path(args.models_dir)
    ltx_ckpt = models_dir / "ltx-video-2b-v0.9.1.safetensors"
    if not ltx_ckpt.exists():
        ltx_ckpt = Path(r"c:\repos\rti\models\ltx-video\ltx-video-2b-v0.9.1.safetensors")
    require_safetensors(ltx_ckpt)

    for p in (SD35_SNAPSHOT / "text_encoder_3").glob("*"):
        if p.suffix in (".bin", ".pt", ".pth", ".ckpt", ".pickle"):
            raise ValueError(f"Prohibited non-safetensors file in text encoder dir: {p}")

    # LTX-Video 0.9.1 requires multiples of 32 spatially and (frames - 1) % 8 == 0 temporally.
    # Enforce native 768x512 resolution and >= 49 frames so dynamic shifting mu and 3D RoPE are in-distribution.
    width = max(768, (args.width // 32) * 32)
    height = max(512, (args.height // 32) * 32)
    raw_frames = max(args.num_frames, 49)
    num_frames = ((raw_frames - 1) // 8) * 8 + 1

    steps = max(args.steps, 40) if args.steps < 30 else args.steps
    guidance_scale = 3.2 if args.guidance_scale > 5.0 else args.guidance_scale
    stg_scale = getattr(args, "stg_scale", 1.5)
    stg_rescale = getattr(args, "stg_rescale", 0.7)
    stg_blocks = (14, 19)
    frame_rate = 25
    decode_timestep = 0.05
    decode_noise_scale = 0.025
    seed = int(args.seed) & 0x7FFFFFFF

    enriched_prompt = enrich_ltx_prompt(args.prompt)

    print(f"[RTI Neural Engine] Starting LTX-Video 2B Inference on {device} (RTX 5090)...", flush=True)
    print(f"  Prompt: '{enriched_prompt}'", flush=True)
    print(f"  Resolution: {width}x{height}, Frames: {num_frames} @ {frame_rate} fps", flush=True)
    print(f"  Steps: {steps}, CFG: {guidance_scale}, STG: {stg_scale} (rescale={stg_rescale}, blocks={stg_blocks}), Seed: {seed}", flush=True)

    # =========================================================================
    # Stage 1: Text Encoding with T5-XXL (alone in VRAM)
    # =========================================================================
    print("Stage 1: Encoding text prompt with T5-XXL (isolated in VRAM)...", flush=True)
    t0 = time.time()
    tok = T5TokenizerFast.from_pretrained(str(SD35_SNAPSHOT / "tokenizer_3"))
    te = T5EncoderModel.from_pretrained(
        str(SD35_SNAPSHOT / "text_encoder_3"),
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    ).to(device)

    enc_pipe = LTXPipeline(scheduler=None, vae=None, text_encoder=te, tokenizer=tok, transformer=None)
    with torch.no_grad():
        pe, pm, ne, nm = enc_pipe.encode_prompt(
            enriched_prompt,
            negative_prompt=LTX_NEGATIVE,
            do_classifier_free_guidance=True,
            max_sequence_length=256,
            device=device,
            dtype=torch.bfloat16,
        )

    del enc_pipe, te, tok
    free_vram()
    print(f"Stage 1 finished in {time.time() - t0:.2f}s (T5-XXL freed from VRAM).", flush=True)

    # =========================================================================
    # Stage 2: LTX-Video 2B DiT Denoising with Multi-Block STG (alone in VRAM)
    # =========================================================================
    print("Stage 2: Loading LTX-Video 2B DiT into VRAM...", flush=True)
    t0 = time.time()
    raw_sd = load_file(str(ltx_ckpt))
    t_sd = convert_ltx_transformer_checkpoint_to_diffusers(raw_sd)
    v_sd = convert_ltx_vae_checkpoint_to_diffusers(raw_sd)
    del raw_sd

    transformer = LTXVideoTransformer3DModel()
    transformer.load_state_dict(t_sd, strict=True)
    del t_sd
    transformer = transformer.to(device=device, dtype=torch.bfloat16).eval()

    scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=1.0,
        use_dynamic_shifting=True,
        base_shift=0.95,
        max_shift=2.05,
        base_image_seq_len=1024,
        max_image_seq_len=4096,
        shift_terminal=0.1,
    )
    pipe = LTXPipeline(
        scheduler=scheduler,
        vae=None,
        text_encoder=None,
        tokenizer=None,
        transformer=transformer,
    )

    tsr, ssr = 8, 32
    lf, lh, lw = (num_frames - 1) // tsr + 1, height // ssr, width // ssr

    gen = torch.Generator(device=device).manual_seed(seed)
    latents = pipe.prepare_latents(
        1,
        transformer.config.in_channels,
        height,
        width,
        num_frames,
        torch.float32,
        device,
        gen,
        None,
    )

    sigmas = np.linspace(1.0, 1.0 / steps, steps)
    mu = calculate_shift(lf * lh * lw, 1024, 4096, 0.95, 2.05)
    timesteps, _ = retrieve_timesteps(scheduler, steps, device, None, sigmas=sigmas, mu=mu)
    rope_scale = (tsr / frame_rate, ssr, ssr)

    use_stg = stg_scale > 0.0
    embeds = torch.cat([ne, pe] + ([pe] if use_stg else []))
    masks = torch.cat([nm, pm] + ([pm] if use_stg else []))
    nb = embeds.shape[0]

    stg_hook = (
        STGHook([transformer.transformer_blocks[b].attn1 for b in stg_blocks])
        if use_stg
        else None
    )

    print(f"Denoising {num_frames} frames over {len(timesteps)} FlowMatch+STG steps...", flush=True)
    t_denoise = time.time()
    with torch.no_grad():
        for i, t in enumerate(timesteps):
            # Apply STG across the primary structural & motion formation steps (first 85% of trajectory)
            step_stg_active = use_stg and (i < int(len(timesteps) * 0.85))
            if stg_hook is not None:
                stg_hook.active = step_stg_active

            x = torch.cat([latents] * nb).to(torch.bfloat16)
            pred = transformer(
                hidden_states=x,
                encoder_hidden_states=embeds,
                timestep=t.expand(nb),
                encoder_attention_mask=masks,
                num_frames=lf,
                height=lh,
                width=lw,
                rope_interpolation_scale=rope_scale,
                return_dict=False,
            )[0].float()

            if use_stg:
                u, c, p = pred.chunk(3)
                cur_stg = stg_scale if step_stg_active else 0.0
                guided = u + guidance_scale * (c - u) + cur_stg * (c - p)
                if stg_rescale > 0.0 and cur_stg > 0.0:
                    factor = c.std() / (guided.std() + 1e-8)
                    guided = guided * (stg_rescale * factor + (1.0 - stg_rescale))
            else:
                u, c = pred.chunk(2)
                guided = u + guidance_scale * (c - u)

            latents = scheduler.step(guided, t, latents, return_dict=False)[0]
            if (i + 1) % 10 == 0 or (i + 1) == len(timesteps):
                print(f"  [ltx] step {i + 1}/{len(timesteps)}", flush=True)

    if stg_hook is not None:
        stg_hook.remove()

    del pipe, transformer, embeds, masks, pe, pm, ne, nm
    free_vram()
    print(f"Stage 2 finished in {time.time() - t_denoise:.2f}s (DiT freed from VRAM).", flush=True)

    # =========================================================================
    # Stage 3: FP32 Timestep-Conditioned 3D Causal VAE Decode (alone in VRAM)
    # =========================================================================
    print("Stage 3: Decoding with FP32 Timestep-Conditioned 128-channel 3D VAE...", flush=True)
    t0 = time.time()
    vae = build_ltx_vae()
    vae.load_state_dict(v_sd, strict=True)
    del v_sd
    vae = vae.to(device=device, dtype=torch.float32).eval()

    lat = LTXPipeline._unpack_latents(latents.float(), lf, lh, lw, 1, 1)
    lat = LTXPipeline._denormalize_latents(
        lat, vae.latents_mean, vae.latents_std, vae.config.scaling_factor
    )
    noise = randn_tensor(lat.shape, generator=gen, device=device, dtype=torch.float32)
    lat = (1.0 - decode_noise_scale) * lat + decode_noise_scale * noise

    with torch.no_grad():
        t_cond = torch.tensor([decode_timestep], device=device, dtype=torch.float32)
        video = vae.decode(lat, t_cond, return_dict=False)[0]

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

    write_mp4_and_previews(frames_u8, Path(args.output), fps=frame_rate)


def main():
    parser = argparse.ArgumentParser(description="LTX-Video 2B Real Neural Inference Engine")
    parser.add_argument("--prompt", type=str, required=True, help="Video prompt")
    parser.add_argument("--output", type=str, required=True, help="Output MP4 file path")
    parser.add_argument("--models_dir", type=str, default=r"c:\repos\rti\models\ltx-video", help="Models directory")
    parser.add_argument("--width", type=int, default=768, help="Video width (multiple of 32)")
    parser.add_argument("--height", type=int, default=512, help="Video height (multiple of 32)")
    parser.add_argument("--num_frames", type=int, default=97, help="Number of frames (8k + 1, e.g. 49, 81, 97, 121)")
    parser.add_argument("--steps", type=int, default=40, help="Flow matching steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--guidance_scale", type=float, default=3.2, help="Classifier-free guidance scale")
    parser.add_argument("--stg_scale", type=float, default=1.5, help="Spatio-Temporal Guidance scale")
    parser.add_argument("--stg_rescale", type=float, default=0.7, help="STG standard deviation rescale factor")
    parser.add_argument("--first_frame", type=str, default=None, help="First frame image for continuation")

    args = parser.parse_args()
    run_ltx_inference(args)


if __name__ == "__main__":
    main()
