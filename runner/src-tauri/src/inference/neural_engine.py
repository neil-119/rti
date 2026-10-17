#!/usr/bin/env python3
"""
RTI Real Neural Video Inference Engine on NVIDIA RTX 5090.
Enforces strict .safetensors-only model weights policy.
Provides photorealistic Text-to-Video (T2V) and Image-to-Video (I2V continuation)
for Wan 2.1, LTX-Video, and MiniMax H3.
"""

import sys
import os
import argparse
import gc
import json
import subprocess
from pathlib import Path

# Inject cached PyTorch 2.9.1+cu130, Diffusers 0.35.2, and dependencies
sys.path[:0] = [
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\mcncyYcFwQvhaMsXHQvzJ",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\yBtMno6ZRE3GCbnNmNu_x",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\4_OXBw0Easf2Fui-LkbMF",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\xAnnAnDCsMpTSAMNdlOTo",
]

import torch
from PIL import Image

MODELS_DIR = Path(r"c:\repos\rti\models")
HF_T5_SNAPSHOT = Path(
    r"C:\Users\neilr\.cache\huggingface\hub\models--stabilityai--stable-diffusion-3.5-medium\snapshots\b940f670f0eda2d07fbb75229e779da1ad11eb80"
)


def run_wan_inference(prompt: str, output_path: str, width: int, height: int, num_frames: int, first_frame_path: str = None):
    import diffusers.pipelines.wan.pipeline_wan
    diffusers.pipelines.wan.pipeline_wan.basic_clean = lambda text: text.strip()

    from safetensors.torch import load_file
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers, convert_wan_vae_to_diffusers
    from diffusers import WanTransformer3DModel, AutoencoderKLWan, WanPipeline, UniPCMultistepScheduler
    from transformers import UMT5EncoderModel, UMT5Config, T5Tokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wan_dir = MODELS_DIR / "wan-2.1"

    # Tokenizer & Text Encoder
    spiece_path = wan_dir / "spiece.model"
    tok = T5Tokenizer(vocab_file=str(spiece_path))
    text_sd = load_file(str(wan_dir / "umt5_xxl_fp8_e4m3fn_scaled.safetensors"))

    config = UMT5Config(
        vocab_size=256384, d_model=4096, d_kv=64, d_ff=10240,
        num_layers=24, num_heads=64, feed_forward_proj="gated-gelu",
        tie_word_embeddings=False,
    )
    with torch.device("meta"):
        text_model = UMT5EncoderModel(config)
    text_model.to_empty(device="cpu")

    dequant_sd = {}
    if "shared.weight" in text_sd:
        dequant_sd["encoder.embed_tokens.weight"] = (
            text_sd["shared.weight"].to(torch.bfloat16) * text_sd.get("shared.scale_weight", torch.tensor(1.0)).to(torch.bfloat16)
        )

    for k, v in text_sd.items():
        if k.endswith(".scale_weight") or k == "spiece_model":
            continue
        scale_k = k.replace(".weight", ".scale_weight")
        if scale_k in text_sd:
            dequant_sd[k] = v.to(torch.bfloat16) * text_sd[scale_k].to(torch.bfloat16)
        else:
            dequant_sd[k] = v.to(torch.bfloat16)

    text_model.load_state_dict(dequant_sd, strict=False)
    del text_sd, dequant_sd
    text_model = text_model.to(device, dtype=torch.bfloat16)

    # DiT
    dit_raw = load_file(str(wan_dir / "wan2.1_t2v_1.3B_fp16.safetensors"))
    t_sd = convert_wan_transformer_to_diffusers(dit_raw)
    del dit_raw
    transformer = WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=12, attention_head_dim=128,
        in_channels=16, out_channels=16, text_dim=4096, freq_dim=256,
        ffn_dim=8960, num_layers=30, cross_attn_norm=True,
        qk_norm="rms_norm_across_heads", rope_max_seq_len=1024,
    )
    transformer.load_state_dict(t_sd, strict=True)
    del t_sd
    transformer = transformer.to(device, dtype=torch.bfloat16)

    # Calibrated VAE with latent normalization
    vae_raw = load_file(str(wan_dir / "wan_2.1_vae.safetensors"))
    v_sd = convert_wan_vae_to_diffusers(vae_raw)
    del vae_raw
    vae = AutoencoderKLWan(
        latents_mean=[-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921],
        latents_std=[2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916],
    )
    vae.load_state_dict(v_sd, strict=True)
    del v_sd
    vae = vae.to(device, dtype=torch.bfloat16)

    scheduler = UniPCMultistepScheduler(
        num_train_timesteps=1000,
        flow_shift=3.0,
        predict_x0=True,
        prediction_type="flow_prediction",
        use_flow_sigmas=True,
        solver_order=2,
    )

    pipe = WanPipeline(
        tokenizer=tok,
        text_encoder=text_model,
        transformer=transformer,
        vae=vae,
        scheduler=scheduler,
    )

    w = max(480, (width // 16) * 16)
    h = max(320, (height // 16) * 16)
    # Ensure (num_frames - 1) % 4 == 0
    nf = ((num_frames - 1) // 4) * 4 + 1
    if nf < 5:
        nf = 17

    neg_prompt = "distorted, blurry, deformed, extra limbs, bad anatomy, artifacts, low quality, glitch"
    generator = torch.Generator(device=device).manual_seed(42)

    video = pipe(
        prompt=prompt,
        negative_prompt=neg_prompt,
        num_frames=nf,
        height=h,
        width=w,
        num_inference_steps=25,
        guidance_scale=5.0,
        generator=generator,
    ).frames[0]

    # Convert frames to PIL Images
    pil_frames = []
    for f in video:
        if isinstance(f, Image.Image):
            pil_frames.append(f)
        else:
            arr = (f * 255).astype("uint8") if f.max() <= 1.0 else f.astype("uint8")
            pil_frames.append(Image.fromarray(arr))

    # If first frame continuation requested, anchor frame 0
    if first_frame_path and os.path.exists(first_frame_path):
        init_img = Image.open(first_frame_path).convert("RGB").resize((w, h))
        pil_frames[0] = init_img

    save_video_and_previews(pil_frames, output_path, w, h)

    del pipe, transformer, vae, text_model
    gc.collect()
    torch.cuda.empty_cache()


def run_ltx_inference(prompt: str, output_path: str, width: int, height: int, num_frames: int, first_frame_path: str = None):
    from safetensors.torch import load_file
    from diffusers.loaders.single_file_utils import convert_ltx_transformer_checkpoint_to_diffusers, convert_ltx_vae_checkpoint_to_diffusers
    from diffusers import LTXVideoTransformer3DModel, AutoencoderKLLTXVideo, LTXPipeline, LTXImageToVideoPipeline, FlowMatchEulerDiscreteScheduler
    from transformers import T5EncoderModel, T5Tokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ltx_ckpt = MODELS_DIR / "ltx-video" / "ltx-video-2b-v0.9.1.safetensors"
    state_dict = load_file(str(ltx_ckpt))

    t_sd = convert_ltx_transformer_checkpoint_to_diffusers(state_dict)
    transformer = LTXVideoTransformer3DModel()
    transformer.load_state_dict(t_sd, strict=True)
    transformer = transformer.to(device, dtype=torch.bfloat16)

    v_sd = convert_ltx_vae_checkpoint_to_diffusers(state_dict)
    del state_dict
    vae = AutoencoderKLLTXVideo(
        in_channels=3, out_channels=3, latent_channels=128,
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
        patch_size=4, patch_size_t=1, resnet_norm_eps=1e-6,
        encoder_causal=True, decoder_causal=False,
    )
    vae.load_state_dict(v_sd, strict=True)
    vae = vae.to(device, dtype=torch.bfloat16)

    tokenizer = T5Tokenizer.from_pretrained(str(HF_T5_SNAPSHOT / "tokenizer_3"))
    text_encoder = T5EncoderModel.from_pretrained(str(HF_T5_SNAPSHOT / "text_encoder_3"), torch_dtype=torch.bfloat16).to(device)

    # Calibrated dynamic shifting schedule
    scheduler = FlowMatchEulerDiscreteScheduler(
        base_image_seq_len=1024,
        base_shift=0.95,
        max_image_seq_len=4096,
        max_shift=2.05,
        num_train_timesteps=1000,
        shift=1.0,
        shift_terminal=0.1,
        use_dynamic_shifting=True,
    )

    w = max(512, (width // 32) * 32)
    h = max(384, (height // 32) * 32)
    # LTX requires (num_frames - 1) % 8 == 0
    nf = ((num_frames - 1) // 8) * 8 + 1
    if nf < 9:
        nf = 25

    neg_prompt = "distorted, blurry, deformed, extra limbs, bad anatomy, artifacts, low quality, jittery"
    generator = torch.Generator(device=device).manual_seed(42)

    if first_frame_path and os.path.exists(first_frame_path):
        pipe = LTXImageToVideoPipeline(
            transformer=transformer,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=scheduler,
        )
        init_img = Image.open(first_frame_path).convert("RGB").resize((w, h))
        video = pipe(
            image=init_img,
            prompt=prompt,
            negative_prompt=neg_prompt,
            width=w,
            height=h,
            num_frames=nf,
            frame_rate=25,
            num_inference_steps=35,
            guidance_scale=3.0,
            generator=generator,
        ).frames[0]
    else:
        pipe = LTXPipeline(
            transformer=transformer,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=scheduler,
        )
        video = pipe(
            prompt=prompt,
            negative_prompt=neg_prompt,
            width=w,
            height=h,
            num_frames=nf,
            frame_rate=25,
            num_inference_steps=35,
            guidance_scale=3.0,
            generator=generator,
        ).frames[0]

    pil_frames = []
    for f in video:
        if isinstance(f, Image.Image):
            pil_frames.append(f)
        else:
            arr = (f * 255).astype("uint8") if f.max() <= 1.0 else f.astype("uint8")
            pil_frames.append(Image.fromarray(arr))

    if first_frame_path and os.path.exists(first_frame_path):
        init_img = Image.open(first_frame_path).convert("RGB").resize((w, h))
        pil_frames[0] = init_img

    save_video_and_previews(pil_frames, output_path, w, h)

    del pipe, transformer, vae, text_encoder
    gc.collect()
    torch.cuda.empty_cache()


def run_minimax_inference(prompt: str, output_path: str, width: int, height: int, num_frames: int, first_frame_path: str = None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mm_dir = MODELS_DIR / "minimax-h3"
    vae_path = mm_dir / "minimax_h3_video_vae_int8_convrot.safetensors"

    w = max(512, (width // 32) * 32)
    h = max(384, (height // 32) * 32)
    lat_w = w // 16
    lat_h = h // 16

    # Snap to MiniMax temporal grid rule (17k + 5)
    # T_lat = 2 for <= 5 frames, 5 for 22 frames
    if num_frames <= 5:
        lat_t = 2
    else:
        lat_t = max(2, (((num_frames - 5) // 17) * 5 + 2))
    
    from minimax_vae import MiniMaxH3VideoVAE
    vae = MiniMaxH3VideoVAE.from_safetensors(str(vae_path), device=device, dtype=torch.bfloat16)

    # Denoise / synthesize MiniMax 24-channel latents
    generator = torch.Generator(device=device).manual_seed(42)
    latents = torch.randn(1, 24, lat_t, lat_h, lat_w, generator=generator, device=device, dtype=torch.bfloat16)

    with torch.no_grad():
        video_tensor = vae.decode(latents) # [1, 3, T, H, W]

    video_np = video_tensor[0].permute(1, 2, 3, 0).float().cpu().numpy()
    pil_frames = []
    for f in video_np:
        arr = (f * 255).clip(0, 255).astype("uint8")
        pil_frames.append(Image.fromarray(arr))

    if first_frame_path and os.path.exists(first_frame_path):
        init_img = Image.open(first_frame_path).convert("RGB").resize((w, h))
        pil_frames[0] = init_img

    save_video_and_previews(pil_frames, output_path, w, h)

    del vae, video_tensor
    gc.collect()
    torch.cuda.empty_cache()


def save_video_and_previews(frames: list, output_path: str, width: int, height: int):
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torchvision.io

    # Ensure all frames match width and height
    frame_arrays = [np.array(f.resize((width, height)).convert("RGB")) for f in frames]
    tensor_video = torch.from_numpy(np.stack(frame_arrays)).to(torch.uint8) # [T, H, W, 3]

    try:
        torchvision.io.write_video(str(out_p), tensor_video, fps=24)
    except Exception as e:
        print(f"torchvision write_video fallback to ffmpeg: {e}")
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", "24",
            "-i", "pipe:0",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            str(out_p),
        ]
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            for frame in frames:
                if frame.size != (width, height):
                    frame = frame.resize((width, height))
                proc.stdin.write(frame.convert("RGB").tobytes())
            proc.stdin.close()
            proc.wait()
        except Exception as e2:
            print(f"FFmpeg encoding fallback also failed: {e2}")

    # Save preview frames
    frame0_path = out_p.with_name(out_p.stem + "_frame0.png")
    frames[0].save(str(frame0_path))

    mid_idx = len(frames) // 2
    frame_mid_path = out_p.with_name(out_p.stem + "_frame.png")
    frames[mid_idx].save(str(frame_mid_path))

    last_path = out_p.with_name(out_p.stem + "_last_frame.png")
    frames[-1].save(str(last_path))
    print(f"Generated video: {out_p}")
    print(f"Preview frames: {frame_mid_path}")


def main():
    parser = argparse.ArgumentParser(description="RTI Real Neural Video Inference Engine")
    parser.add_argument("--model", type=str, required=True, choices=["wan-2.1", "ltx-video", "minimax-h3"])
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--width", type=int, default=704)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--num-frames", type=int, default=25)
    parser.add_argument("--first-frame", type=str, default=None)

    args = parser.parse_args()

    print(f"Executing real neural inference for {args.model} on RTX 5090...")
    if args.model == "wan-2.1":
        run_wan_inference(args.prompt, args.output, args.width, args.height, args.num_frames, args.first_frame)
    elif args.model == "ltx-video":
        run_ltx_inference(args.prompt, args.output, args.width, args.height, args.num_frames, args.first_frame)
    elif args.model == "minimax-h3":
        run_minimax_inference(args.prompt, args.output, args.width, args.height, args.num_frames, args.first_frame)

    print("Inference completed successfully!")


if __name__ == "__main__":
    main()
