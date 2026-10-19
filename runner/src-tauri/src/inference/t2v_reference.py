#!/usr/bin/env python3
"""
RTI reference text-to-video script (Wan 2.1 T2V 1.3B, LTX-Video 2B v0.9.1).

Self-contained: loads ONLY local .safetensors weights, one model in VRAM at a
time (text encoder -> freed -> DiT -> freed -> VAE).

Fixes vs. the original neural_engine.py:
  Wan 2.1
    * VAE runs in float32 (bf16 Wan VAE decode produces blotchy/blocky textures).
    * Native 832x480, 81 frames (21 latent frames) = training distribution.
    * 50 UniPC steps, flow_shift=3.0 (480p), CFG 5.0, official negative prompt.
    * Saved at 16 fps (Wan's native rate; 24 fps makes motion look rushed).
    * UMT5 FP8 dequant done in fp32 (weight_fp8 * scale_weight) and loaded strict.
  LTX-Video 0.9.1
    * Spatio-Temporal Guidance (STG-A, block 19, scale 1.0, rescale 0.7).
    * Timestep-conditioned VAE decode (decode_timestep=0.05, noise 0.025).
    * 768x512, 121 frames, 40 steps, CFG 3.0, frame_rate used consistently
      for RoPE conditioning AND the output file.
"""

import argparse
import gc
import subprocess
import sys
import time
from pathlib import Path

sys.path[:0] = [
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\mcncyYcFwQvhaMsXHQvzJ",  # torch 2.9.1+cu130
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\yBtMno6ZRE3GCbnNmNu_x",  # torchvision 0.24.1+cu130
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\4_OXBw0Easf2Fui-LkbMF",  # diffusers 0.35.2
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\xAnnAnDCsMpTSAMNdlOTo",  # sentencepiece 0.2.1
]

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

MODELS_DIR = Path(r"C:\repos\rti\models")
SD35_SNAPSHOT = Path(
    r"C:\Users\neilr\.cache\huggingface\hub\models--stabilityai--stable-diffusion-3.5-medium"
    r"\snapshots\b940f670f0eda2d07fbb75229e779da1ad11eb80"
)
DEVICE = "cuda"

DEFAULT_PROMPT = (
    "Photorealistic video of an athletic woman in sports attire powerfully kicking a soccer ball "
    "on a lush green stadium pitch at golden hour."
)

# Official Wan 2.1 negative prompt (from Wan-Video/Wan2.1 shared_config.py).
WAN_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)
# Official LTX-Video negative prompt + anatomical constraints.
LTX_NEGATIVE = (
    "worst quality, inconsistent motion, blurry, jittery, distorted, deformed body, "
    "extra limbs, extra legs, extra arms, fused legs, mutated hands, bad anatomy, "
    "warped face, melted face, duplicate people, multiple soccer balls, clone, "
    "amateur, low resolution, compression artifacts, watermark, text"
)


def enrich_ltx_prompt(prompt: str) -> str:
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


def require_safetensors(path: Path) -> Path:
    if path.suffix != ".safetensors":
        raise ValueError(f"Refusing non-.safetensors weight file: {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def free():
    """Callers must `del` their own references first; this only reclaims memory."""
    gc.collect()
    torch.cuda.empty_cache()


def save_mp4(frames: np.ndarray, out: Path, fps: int):
    """frames: (F, H, W, 3) float in [0,1]."""
    out.parent.mkdir(parents=True, exist_ok=True)
    u8 = (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
    f, h, w, _ = u8.shape
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
           "-c:v", "libx264", "-preset", "slow", "-crf", "12", "-pix_fmt", "yuv420p", str(out)]
    subprocess.run(cmd, input=u8.tobytes(), check=True)
    from PIL import Image
    for tag, idx in (("first", 0), ("mid", f // 2), ("last", f - 1)):
        Image.fromarray(u8[idx]).save(out.with_name(f"{out.stem}_{tag}.png"))
    print(f"Saved {out} ({f} frames, {w}x{h} @ {fps} fps)")


# --------------------------------------------------------------------------- #
# Wan 2.1 T2V 1.3B
# --------------------------------------------------------------------------- #
def load_umt5_fp8_scaled(path: Path):
    """ComfyUI 'scaled_fp8' UMT5-XXL -> HF UMT5EncoderModel (bf16).
    Dequant: W = fp8_weight.float() * scale_weight (per-tensor scalar)."""
    from transformers import UMT5Config, UMT5EncoderModel

    cfg = UMT5Config(vocab_size=256384, d_model=4096, d_kv=64, d_ff=10240, num_layers=24,
                     num_heads=64, feed_forward_proj="gated-gelu", tie_word_embeddings=False)
    with torch.device("meta"):
        model = UMT5EncoderModel(cfg)

    sd = {}
    with safe_open(str(path), "pt") as f:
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
    model.load_state_dict(sd, strict=True, assign=True)  # strict: no silently-random weights
    return model.eval()


def run_wan(prompt, out, width, height, num_frames, steps, guidance, seed):
    import diffusers.pipelines.wan.pipeline_wan as pw
    pw.basic_clean = lambda text: text.strip()  # ftfy not installed
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
    from diffusers.loaders.single_file_utils import (convert_wan_transformer_to_diffusers,
                                                     convert_wan_vae_to_diffusers)
    from transformers import T5Tokenizer

    wan = MODELS_DIR / "wan-2.1"
    assert width % 16 == 0 and height % 16 == 0 and (num_frames - 1) % 4 == 0

    # 1) Text encoding (UMT5 alone in VRAM)
    t0 = time.time()
    tok = T5Tokenizer(vocab_file=str(wan / "spiece.model"), legacy=False)
    te = load_umt5_fp8_scaled(require_safetensors(wan / "umt5_xxl_fp8_e4m3fn_scaled.safetensors")).to(DEVICE)
    enc = WanPipeline(tokenizer=tok, text_encoder=te, transformer=None, vae=None, scheduler=None)
    with torch.no_grad():
        pe, ne = enc.encode_prompt(prompt, WAN_NEGATIVE, do_classifier_free_guidance=True,
                                   max_sequence_length=512, device=DEVICE, dtype=torch.bfloat16)
    del enc, te
    free()
    print(f"[wan] text encoded in {time.time() - t0:.1f}s")

    # 2) DiT + VAE (VAE in fp32!)
    t_sd = convert_wan_transformer_to_diffusers(load_file(str(require_safetensors(wan / "wan2.1_t2v_1.3B_fp16.safetensors"))))
    transformer = WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=12, attention_head_dim=128, in_channels=16,
        out_channels=16, text_dim=4096, freq_dim=256, ffn_dim=8960, num_layers=30,
        cross_attn_norm=True, qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=1024)
    transformer.load_state_dict(t_sd, strict=True)
    del t_sd
    transformer = transformer.to(DEVICE, dtype=torch.bfloat16).eval()

    v_sd = convert_wan_vae_to_diffusers(load_file(str(require_safetensors(wan / "wan_2.1_vae.safetensors"))))
    vae = AutoencoderKLWan()  # default config == official latents_mean / latents_std
    vae.load_state_dict(v_sd, strict=True)
    del v_sd
    vae = vae.to(DEVICE, dtype=torch.float32).eval()

    scheduler = UniPCMultistepScheduler(num_train_timesteps=1000, prediction_type="flow_prediction",
                                        use_flow_sigmas=True, flow_shift=3.0, solver_order=2,
                                        predict_x0=True)
    pipe = WanPipeline(tokenizer=None, text_encoder=None, transformer=transformer, vae=vae, scheduler=scheduler)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    t0 = time.time()
    with torch.no_grad():
        frames = pipe(prompt_embeds=pe, negative_prompt_embeds=ne, height=height, width=width,
                      num_frames=num_frames, num_inference_steps=steps, guidance_scale=guidance,
                      generator=gen, output_type="np").frames[0]
    print(f"[wan] generated in {time.time() - t0:.1f}s")
    del pipe, transformer, vae
    free()
    save_mp4(frames, out, fps=16)


# --------------------------------------------------------------------------- #
# LTX-Video 2B v0.9.1 (+ Multi-Block Skip-Layer STG)
# --------------------------------------------------------------------------- #
class STGHook:
    """Skip-Layer / Spatio-Temporal Guidance (STG): on the perturbed batch slice,
    zero out self-attention output so `hidden_states + gate_msa * attn1_out`
    cleanly skips spatio-temporal self-attention."""

    def __init__(self, attn_modules):
        self.active = False
        self.n = 1
        self.handles = [m.register_forward_hook(self._hook) for m in attn_modules]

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


def run_ltx(prompt, out, width, height, num_frames, steps, guidance, seed,
            stg_scale=1.5, stg_rescale=0.7, stg_blocks=(14, 19), frame_rate=25,
            decode_timestep=0.05, decode_noise_scale=0.025):
    from diffusers import AutoencoderKLLTXVideo, FlowMatchEulerDiscreteScheduler, LTXPipeline, LTXVideoTransformer3DModel
    from diffusers.loaders.single_file_utils import (convert_ltx_transformer_checkpoint_to_diffusers,
                                                     convert_ltx_vae_checkpoint_to_diffusers)
    from diffusers.pipelines.ltx.pipeline_ltx import calculate_shift, retrieve_timesteps
    from diffusers.utils.torch_utils import randn_tensor
    from transformers import T5EncoderModel, T5TokenizerFast

    assert width % 32 == 0 and height % 32 == 0 and (num_frames - 1) % 8 == 0
    enriched_prompt = enrich_ltx_prompt(prompt)

    # 1) Text encoding (T5-XXL alone in VRAM; SD3.5 text_encoder_3 == T5 v1.1 XXL)
    t0 = time.time()
    for p in (SD35_SNAPSHOT / "text_encoder_3").glob("*"):
        if p.suffix in (".bin", ".pt", ".pth", ".ckpt"):
            raise ValueError(f"Non-safetensors weight present: {p}")
    tok = T5TokenizerFast.from_pretrained(str(SD35_SNAPSHOT / "tokenizer_3"))
    te = T5EncoderModel.from_pretrained(str(SD35_SNAPSHOT / "text_encoder_3"), torch_dtype=torch.bfloat16,
                                        use_safetensors=True).to(DEVICE)
    enc = LTXPipeline(scheduler=None, vae=None, text_encoder=te, tokenizer=tok, transformer=None)
    with torch.no_grad():
        pe, pm, ne, nm = enc.encode_prompt(enriched_prompt, LTX_NEGATIVE, do_classifier_free_guidance=True,
                                           max_sequence_length=256, device=DEVICE, dtype=torch.bfloat16)
    del enc, te
    free()
    print(f"[ltx] text encoded in {time.time() - t0:.1f}s")

    # 2) DiT
    ckpt = str(require_safetensors(MODELS_DIR / "ltx-video" / "ltx-video-2b-v0.9.1.safetensors"))
    sd = load_file(ckpt)
    transformer = LTXVideoTransformer3DModel()
    transformer.load_state_dict(convert_ltx_transformer_checkpoint_to_diffusers(sd), strict=True)
    transformer = transformer.to(DEVICE, dtype=torch.bfloat16).eval()
    vae_sd = convert_ltx_vae_checkpoint_to_diffusers(sd)
    del sd

    scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=True, base_shift=0.95, max_shift=2.05,
        base_image_seq_len=1024, max_image_seq_len=4096, shift_terminal=0.1)
    pipe = LTXPipeline(scheduler=scheduler, vae=None, text_encoder=None, tokenizer=None, transformer=transformer)
    tsr, ssr = 8, 32
    lf, lh, lw = (num_frames - 1) // tsr + 1, height // ssr, width // ssr

    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    latents = pipe.prepare_latents(1, transformer.config.in_channels, height, width, num_frames,
                                   torch.float32, DEVICE, gen, None)
    sigmas = np.linspace(1.0, 1 / steps, steps)
    mu = calculate_shift(lf * lh * lw, 1024, 4096, 0.95, 2.05)
    timesteps, _ = retrieve_timesteps(scheduler, steps, DEVICE, None, sigmas=sigmas, mu=mu)
    rope_scale = (tsr / frame_rate, ssr, ssr)

    use_stg = stg_scale > 0
    embeds = torch.cat([ne, pe] + ([pe] if use_stg else []))
    masks = torch.cat([nm, pm] + ([pm] if use_stg else []))
    nb = embeds.shape[0]
    stg = STGHook([transformer.transformer_blocks[b].attn1 for b in stg_blocks]) if use_stg else None

    t0 = time.time()
    with torch.no_grad():
        for i, t in enumerate(timesteps):
            step_stg = use_stg and (i < int(len(timesteps) * 0.85))
            if stg:
                stg.active = step_stg
            x = torch.cat([latents] * nb).to(torch.bfloat16)
            pred = transformer(hidden_states=x, encoder_hidden_states=embeds, timestep=t.expand(nb),
                               encoder_attention_mask=masks, num_frames=lf, height=lh, width=lw,
                               rope_interpolation_scale=rope_scale, return_dict=False)[0].float()
            if use_stg:
                u, c, p = pred.chunk(3)
                cur_stg = stg_scale if step_stg else 0.0
                guided = u + guidance * (c - u) + cur_stg * (c - p)
                if stg_rescale > 0 and cur_stg > 0:
                    factor = c.std() / (guided.std() + 1e-8)
                    guided = guided * (stg_rescale * factor + (1 - stg_rescale))
            else:
                u, c = pred.chunk(2)
                guided = u + guidance * (c - u)
            latents = scheduler.step(guided, t, latents, return_dict=False)[0]
            if i % 10 == 0 or i == len(timesteps) - 1:
                print(f"[ltx] step {i + 1}/{len(timesteps)}")
    print(f"[ltx] denoised in {time.time() - t0:.1f}s")
    if stg:
        stg.remove()
    del pipe, transformer
    free()

    # 3) VAE decode in FP32 (timestep-conditioned, as LTX 0.9.1 was trained)
    vae = AutoencoderKLLTXVideo(
        in_channels=3, out_channels=3, latent_channels=128, block_out_channels=(128, 256, 512, 512),
        decoder_block_out_channels=(256, 512, 1024), layers_per_block=(4, 3, 3, 3, 4),
        decoder_layers_per_block=(5, 6, 7, 8), spatio_temporal_scaling=(True, True, True, False),
        decoder_spatio_temporal_scaling=(True, True, True), decoder_inject_noise=(True, True, True, False),
        upsample_residual=(True, True, True), upsample_factor=(2, 2, 2), timestep_conditioning=True,
        patch_size=4, patch_size_t=1, resnet_norm_eps=1e-6, encoder_causal=True, decoder_causal=False)
    vae.load_state_dict(vae_sd, strict=True)
    del vae_sd
    vae = vae.to(DEVICE, dtype=torch.float32).eval()

    lat = LTXPipeline._unpack_latents(latents.float(), lf, lh, lw, 1, 1)
    lat = LTXPipeline._denormalize_latents(lat, vae.latents_mean, vae.latents_std, vae.config.scaling_factor)
    noise = randn_tensor(lat.shape, generator=gen, device=DEVICE, dtype=torch.float32)
    lat = (1 - decode_noise_scale) * lat + decode_noise_scale * noise
    with torch.no_grad():
        video = vae.decode(lat, torch.tensor([decode_timestep], device=DEVICE,
                                             dtype=torch.float32), return_dict=False)[0]
    frames = ((video[0].float().permute(1, 2, 3, 0) + 1) / 2).cpu().numpy()  # (F,H,W,C)
    del vae, video, lat
    free()
    save_mp4(frames, out, fps=frame_rate)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["wan-2.1", "ltx-video"])
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--output", required=True)
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--num-frames", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--guidance", type=float)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stg-scale", type=float, default=1.0, help="LTX only; 0 disables STG")
    a = ap.parse_args()

    out = Path(a.output)
    if a.model == "wan-2.1":
        run_wan(a.prompt, out, a.width or 832, a.height or 480, a.num_frames or 81,
                a.steps or 50, a.guidance or 5.0, a.seed)
    else:
        run_ltx(a.prompt, out, a.width or 768, a.height or 512, a.num_frames or 121,
                a.steps or 40, a.guidance or 3.0, a.seed, stg_scale=a.stg_scale)


if __name__ == "__main__":
    main()
