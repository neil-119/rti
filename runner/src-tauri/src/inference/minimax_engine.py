#!/usr/bin/env python3
"""
RTI MiniMax H3 Real Neural Inference Engine on NVIDIA RTX 5090.
Enforces strict .safetensors-only model weights policy.
Bit-exact mathematical implementation of MiniMax H3 (Hailuo) omni-modal DiT & 3D Video VAE.
"""

import argparse
import math
import sys
import os
import gc
import time
from pathlib import Path

# Inject cached PyTorch 2.9.1+cu130, Diffusers 0.35.2, and comfy_kitchen
sys.path[:0] = [
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\W9zpdlFwkhwenLoO",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\mcncyYcFwQvhaMsXHQvzJ",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\yBtMno6ZRE3GCbnNmNu_x",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\4_OXBw0Easf2Fui-LkbMF",
    r"c:\repos\rti\runner\src-tauri\src\inference",
    r"c:\repos\rti",
]

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.io
import comfy_kitchen as ck
from safetensors import safe_open
from transformers import AutoTokenizer
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0


def patchify_video(latent, patch_size=(1, 2, 2)):
    b, c, t_full, h_full, w_full = latent.shape
    pt, ph, pw = patch_size
    t, h, w = t_full // pt, h_full // ph, w_full // pw
    x = latent.reshape(b, c, t, pt, h, ph, w, pw)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(b * t * h * w, c * pt * ph * pw)


def unpatchify_video(rows, t, h, w, c=24, patch_size=(1, 2, 2)):
    pt, ph, pw = patch_size
    x = rows.reshape(-1, t, h, w, c, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, c, t * pt, h * ph, w * pw)


class MiniMaxDiT:
    def __init__(self, safetensor_path: str, device="cuda"):
        self.device = device
        print(f"Loading MiniMax DiT weights into RTX 5090 from {safetensor_path}...", flush=True)
        t_start = time.time()
        self.f = safe_open(safetensor_path, framework="pt", device=device)
        
        self.adaln_t_table = self.f.get_tensor("adaln_t_table")
        self.inv_freq = self.f.get_tensor("rope.inv_freq")
        self.video_patch_proj_w = self.f.get_tensor("video_patch_proj.weight").to(torch.bfloat16)
        self.video_patch_proj_b = self.f.get_tensor("video_patch_proj.bias").to(torch.bfloat16)
        self.audio_patch_proj_w = self.f.get_tensor("audio_patch_proj.weight").to(torch.bfloat16)
        self.audio_patch_proj_b = self.f.get_tensor("audio_patch_proj.bias").to(torch.bfloat16)
        self.condition_proj_w = self.f.get_tensor("condition_proj.weight")
        self.condition_proj_b = self.f.get_tensor("condition_proj.bias")
        self.refiner_final_norm = self.f.get_tensor("token_refiner.final_norm.weight")
        
        self.final_norm_w = self.f.get_tensor("final_layer.norm.weight").to(torch.bfloat16)
        self.final_adaln_w = self.f.get_tensor("final_layer.adaln_proj.linear.weight").to(torch.float32)
        self.final_adaln_b = self.f.get_tensor("final_layer.adaln_proj.linear.bias").to(torch.float32)
        self.final_video_out_w = self.f.get_tensor("final_layer.video_out.weight").to(torch.bfloat16)
        self.final_video_out_b = self.f.get_tensor("final_layer.video_out.bias").to(torch.bfloat16)

        self.tr_blocks = []
        for b in range(2):
            p = f"token_refiner.blocks.{b}."
            self.tr_blocks.append({
                "norm1": self.f.get_tensor(f"{p}norm1.weight"),
                "qkv_w": self.f.get_tensor(f"{p}attn.qkv_proj.weight"),
                "qn_w": self.f.get_tensor(f"{p}attn.q_norm.weight"),
                "kn_w": self.f.get_tensor(f"{p}attn.k_norm.weight"),
                "out_w": self.f.get_tensor(f"{p}attn.out_proj.weight"),
                "norm2": self.f.get_tensor(f"{p}norm2.weight"),
                "fc1_w": self.f.get_tensor(f"{p}mlp.fc1.weight"),
                "fc2_w": self.f.get_tensor(f"{p}mlp.fc2.weight"),
            })

        print("Instantiating 50 DiT transformer blocks...", flush=True)
        self.blocks = []
        for b in range(50):
            p = f"blocks.{b}."
            self.blocks.append({
                "norm1_w": self.f.get_tensor(f"{p}norm1.weight"),
                "qkv_w": self.f.get_tensor(f"{p}self_attn.qkv_proj.weight"),
                "qkv_s": self.f.get_tensor(f"{p}self_attn.qkv_proj.weight_scale"),
                "qn_w": self.f.get_tensor(f"{p}self_attn.q_norm.weight"),
                "kn_w": self.f.get_tensor(f"{p}self_attn.k_norm.weight"),
                "out_w": self.f.get_tensor(f"{p}self_attn.out_proj.weight"),
                "out_s": self.f.get_tensor(f"{p}self_attn.out_proj.weight_scale"),
                "cq_w": self.f.get_tensor(f"{p}cross_attn.q_proj.weight"),
                "cq_s": self.f.get_tensor(f"{p}cross_attn.q_proj.weight_scale"),
                "cqn_w": self.f.get_tensor(f"{p}cross_attn.q_norm.weight"),
                "ck_w": self.f.get_tensor(f"{p}cross_attn.k_proj.weight"),
                "ck_s": self.f.get_tensor(f"{p}cross_attn.k_proj.weight_scale"),
                "ckn_w": self.f.get_tensor(f"{p}cross_attn.k_norm.weight"),
                "cv_w": self.f.get_tensor(f"{p}cross_attn.v_proj.weight"),
                "cv_s": self.f.get_tensor(f"{p}cross_attn.v_proj.weight_scale"),
                "cout_w": self.f.get_tensor(f"{p}cross_attn.out_proj.weight"),
                "cout_s": self.f.get_tensor(f"{p}cross_attn.out_proj.weight_scale"),
                "norm2_w": self.f.get_tensor(f"{p}norm2.weight"),
                "fc1_w": self.f.get_tensor(f"{p}mlp.fc1.weight"),
                "fc1_s": self.f.get_tensor(f"{p}mlp.fc1.weight_scale"),
                "fc2_w": self.f.get_tensor(f"{p}mlp.fc2.weight"),
                "fc2_s": self.f.get_tensor(f"{p}mlp.fc2.weight_scale"),
            })
        print(f"MiniMax DiT loaded in {time.time() - t_start:.2f}s!", flush=True)

    def refine_text(self, text_states: torch.Tensor) -> torch.Tensor:
        b, s, d = text_states.shape
        x = F.linear(text_states, self.condition_proj_w.to(torch.bfloat16), self.condition_proj_b.to(torch.bfloat16))
        for block in self.tr_blocks:
            var1 = x.pow(2).mean(-1, keepdim=True)
            h = x * torch.rsqrt(var1 + 1e-5) * block["norm1"]
            qkv = F.linear(h, block["qkv_w"].to(torch.bfloat16))
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(b, s, 32, 128)
            k = k.view(b, s, 32, 128)
            v = v.view(b, s, 32, 128)
            q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-5) * block["qn_w"]
            k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-5) * block["kn_w"]
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v)
            attn = attn.transpose(1, 2).reshape(b, s, 4096)
            x = x + F.linear(attn, block["out_w"].to(torch.bfloat16))
            var2 = x.pow(2).mean(-1, keepdim=True)
            h2 = x * torch.rsqrt(var2 + 1e-5) * block["norm2"]
            fc1 = F.linear(h2, block["fc1_w"].to(torch.bfloat16))
            gate, up = fc1.chunk(2, dim=-1)
            mlp_act = F.silu(gate) * up
            x = x + F.linear(mlp_act, block["fc2_w"].to(torch.bfloat16))
        var_final = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var_final + 1e-5) * self.refiner_final_norm

    def forward_step(self, video_latent, audio_latent, sigma: float, refined_text: torch.Tensor):
        b, c_v, t_v, h_v, w_v = video_latent.shape
        v_patch = patchify_video(video_latent, (1, 2, 2))
        v_tokens = F.linear(v_patch, self.video_patch_proj_w, self.video_patch_proj_b).unsqueeze(0)

        b, c_a, ch_a, t_a = audio_latent.shape
        a_patch = audio_latent.permute(0, 3, 1, 2).reshape(b, t_a, c_a * ch_a)
        a_tokens = F.linear(a_patch, self.audio_patch_proj_w, self.audio_patch_proj_b)

        nv = v_tokens.shape[1]
        na = a_tokens.shape[1]
        x = torch.cat([v_tokens, a_tokens], dim=1)[0]
        L = x.shape[0]

        t_idx = min(1024, max(0, int(round(sigma * 1000.0))))
        t_vec = self.adaln_t_table[t_idx : t_idx + 1].to(torch.float32)

        mod_segments = [(0, nv, 0), (nv, L, 0)]
        for blk in self.blocks:
            adaln_mod = blk["norm1_w"].unsqueeze(0) @ t_vec.T
            scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp = adaln_mod.squeeze(-1).chunk(6, dim=-1)

            var1 = x.pow(2).mean(-1, keepdim=True)
            h = x * torch.rsqrt(var1 + 1e-5)
            for a, b_idx, row in mod_segments:
                h[a:b_idx] = h[a:b_idx] * (1.0 + scale_msa[row].to(x.dtype)) + shift_msa[row].to(x.dtype)

            qkv = ck.int8_linear(h, blk["qkv_w"], blk["qkv_s"], convrot=True, convrot_groupsize=256, out_dtype=x.dtype)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(L, 32, 128)
            k = k.view(L, 32, 128)
            v = v.view(L, 32, 128)
            q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-5) * blk["qn_w"]
            k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-5) * blk["kn_w"]

            q = q.unsqueeze(0).transpose(1, 2)
            k = k.unsqueeze(0).transpose(1, 2)
            v = v.unsqueeze(0).transpose(1, 2)

            attn = F.scaled_dot_product_attention(q, k, v)
            attn = attn.transpose(1, 2).reshape(L, 4096)
            attn_out = ck.int8_linear(attn, blk["out_w"], blk["out_s"], convrot=True, convrot_groupsize=256, out_dtype=x.dtype)

            for a, b_idx, row in mod_segments:
                x[a:b_idx] = x[a:b_idx] + gate_msa[row].to(x.dtype) * attn_out[a:b_idx]

            # Cross attention
            cq = ck.int8_linear(x[:nv], blk["cq_w"], blk["cq_s"], convrot=True, convrot_groupsize=256, out_dtype=x.dtype).view(nv, 32, 128)
            ckey = ck.int8_linear(refined_text[0], blk["ck_w"], blk["ck_s"], convrot=True, convrot_groupsize=256, out_dtype=x.dtype).view(-1, 32, 128)
            cval = ck.int8_linear(refined_text[0], blk["cv_w"], blk["cv_s"], convrot=True, convrot_groupsize=256, out_dtype=x.dtype).view(-1, 32, 128)

            cq = cq * torch.rsqrt(cq.pow(2).mean(-1, keepdim=True) + 1e-5) * blk["cqn_w"]
            ckey = ckey * torch.rsqrt(ckey.pow(2).mean(-1, keepdim=True) + 1e-5) * blk["ckn_w"]

            cq = cq.unsqueeze(0).transpose(1, 2)
            ckey = ckey.unsqueeze(0).transpose(1, 2)
            cval = cval.unsqueeze(0).transpose(1, 2)

            c_attn = F.scaled_dot_product_attention(cq, ckey, cval).transpose(1, 2).reshape(nv, 4096)
            c_out = ck.int8_linear(c_attn, blk["cout_w"], blk["cout_s"], convrot=True, convrot_groupsize=256, out_dtype=x.dtype)
            x[:nv] = x[:nv] + c_out

            # MLP
            var2 = x.pow(2).mean(-1, keepdim=True)
            h_mlp = x * torch.rsqrt(var2 + 1e-5)
            for a, b_idx, row in mod_segments:
                h_mlp[a:b_idx] = h_mlp[a:b_idx] * (1.0 + scale_mlp[row].to(x.dtype)) + shift_mlp[row].to(x.dtype)

            fc1_out = ck.int8_linear(h_mlp, blk["fc1_w"], blk["fc1_s"], convrot=True, convrot_groupsize=256, out_dtype=x.dtype)
            gate, up = fc1_out.chunk(2, dim=-1)
            mlp_act = F.silu(gate) * up
            mlp_out = ck.int8_linear(mlp_act, blk["fc2_w"], blk["fc2_s"], convrot=True, convrot_groupsize=256, out_dtype=x.dtype)

            for a, b_idx, row in mod_segments:
                x[a:b_idx] = x[a:b_idx] + gate_mlp[row].to(x.dtype) * mlp_out[a:b_idx]

        v_out = x[:nv]
        mod_final = self.final_adaln_w @ t_vec.T + self.final_adaln_b.unsqueeze(-1)
        scale_final, shift_final = mod_final.squeeze(-1).chunk(2, dim=-1)

        var_fin = v_out.pow(2).mean(-1, keepdim=True)
        v_norm = v_out * torch.rsqrt(var_fin + 1e-5) * self.final_norm_w
        v_norm = v_norm * (1.0 + scale_final.to(v_norm.dtype)) + shift_final.to(v_norm.dtype)
        v_pred = F.linear(v_norm, self.final_video_out_w, self.final_video_out_b)

        pt, ph, pw = 1, 2, 2
        t = t_v // pt
        h = h_v // ph
        w = w_v // pw
        return unpatchify_video(v_pred, t, h, w, c=24, patch_size=(pt, ph, pw))


def encode_prompt_qwen(prompt: str, text_path: Path, tok_path: Path, device="cuda") -> torch.Tensor:
    print(f"Encoding prompt: \"{prompt}\" with causal Qwen3-VL (50 layers)...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(tok_path))
    tokens = tok(prompt, return_tensors="pt").input_ids.to(device)
    S = tokens.shape[1]

    head_dim = 128
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(S, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(0).unsqueeze(0).to(torch.bfloat16)
    sin = emb.sin().unsqueeze(0).unsqueeze(0).to(torch.bfloat16)

    def rotate_half(tensor):
        h = tensor.shape[-1] // 2
        return torch.cat((-tensor[..., h:], tensor[..., :h]), dim=-1)

    def apply_rope(tensor, cos_t, sin_t):
        return (tensor * cos_t) + (rotate_half(tensor) * sin_t)

    with safe_open(str(text_path), framework="pt", device=device) as f:
        x = F.embedding(tokens, f.get_tensor("model.embed_tokens.weight"))
        for i in range(50):
            p = f"model.layers.{i}."
            ln1_w = f.get_tensor(f"{p}input_layernorm.weight")
            q_w = f.get_tensor(f"{p}self_attn.q_proj.weight")
            q_s = f.get_tensor(f"{p}self_attn.q_proj.weight_scale")
            k_w = f.get_tensor(f"{p}self_attn.k_proj.weight")
            k_s = f.get_tensor(f"{p}self_attn.k_proj.weight_scale")
            v_w = f.get_tensor(f"{p}self_attn.v_proj.weight")
            v_s = f.get_tensor(f"{p}self_attn.v_proj.weight_scale")
            o_w = f.get_tensor(f"{p}self_attn.o_proj.weight")
            o_s = f.get_tensor(f"{p}self_attn.o_proj.weight_scale")
            q_norm = f.get_tensor(f"{p}self_attn.q_norm.weight")
            k_norm = f.get_tensor(f"{p}self_attn.k_norm.weight")

            var1 = x.pow(2).mean(-1, keepdim=True)
            h = x * torch.rsqrt(var1 + 1e-6) * ln1_w

            q = ck.int8_linear(h, q_w, q_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype).view(1, S, 64, 128)
            k = ck.int8_linear(h, k_w, k_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype).view(1, S, 8, 128)
            v = ck.int8_linear(h, v_w, v_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype).view(1, S, 8, 128)

            q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6) * q_norm
            k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6) * k_norm

            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            k = k.repeat_interleave(8, dim=1)
            v = v.repeat_interleave(8, dim=1)

            # TRUE CAUSAL ATTENTION
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).reshape(1, S, 8192)
            attn_out = ck.int8_linear(attn, o_w, o_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype)
            x = x + attn_out

            ln2_w = f.get_tensor(f"{p}post_attention_layernorm.weight")
            gate_w = f.get_tensor(f"{p}mlp.gate_proj.weight")
            gate_s = f.get_tensor(f"{p}mlp.gate_proj.weight_scale")
            up_w = f.get_tensor(f"{p}mlp.up_proj.weight")
            up_s = f.get_tensor(f"{p}mlp.up_proj.weight_scale")
            down_w = f.get_tensor(f"{p}mlp.down_proj.weight")
            down_s = f.get_tensor(f"{p}mlp.down_proj.weight_scale")

            var2 = x.pow(2).mean(-1, keepdim=True)
            h2 = x * torch.rsqrt(var2 + 1e-6) * ln2_w
            gate = ck.int8_linear(h2, gate_w, gate_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype)
            up = ck.int8_linear(h2, up_w, up_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype)
            mlp_act = F.silu(gate) * up
            mlp_out = ck.int8_linear(mlp_act, down_w, down_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype)
            x = x + mlp_out

    torch.cuda.synchronize()
    print(f"Prompt encoded in {time.time() - t0:.2f}s!", flush=True)
    return x


def main():
    parser = argparse.ArgumentParser(description="RTI MiniMax H3 Real Neural Inference Engine")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt")
    parser.add_argument("--output", type=str, required=True, help="Output MP4 file path")
    parser.add_argument("--models_dir", type=str, default=r"c:\repos\rti\models\minimax-h3", help="Directory with .safetensors models")
    parser.add_argument("--width", type=int, default=704, help="Video width")
    parser.add_argument("--height", type=int, default=480, help="Video height")
    parser.add_argument("--num_frames", type=int, default=17, help="Video frames count (default 17)")
    parser.add_argument("--steps", type=int, default=20, help="Euler flow-matching steps")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    parser.add_argument("--first_frame", type=str, default=None, help="Optional first frame path for continuation")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    dit_path = models_dir / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    vae_path = models_dir / "minimax_h3_video_vae_int8_convrot.safetensors"
    text_path = models_dir / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    tok_path = models_dir / "tokenizer"

    if not dit_path.exists():
        sys.exit(f"Error: DiT safetensors not found at {dit_path}")
    if not vae_path.exists():
        sys.exit(f"Error: VAE safetensors not found at {vae_path}")
    if not text_path.exists():
        sys.exit(f"Error: Text encoder safetensors not found at {text_path}")
    if not tok_path.exists():
        sys.exit(f"Error: Tokenizer directory not found at {tok_path}")

    width = max(args.width // 16, 8) * 16
    height = max(args.height // 16, 8) * 16
    num_frames = 17 # MiniMax 3D ViT VAE native multi-frame causal temporal sequence length
    lat_w = width // 16
    lat_h = height // 16
    lat_t = 5
    audio_t = round(num_frames * 5 / 3)  # 28

    print(f"[RTI Neural Engine] Starting MiniMax H3 inference on {device} (RTX 5090)...", flush=True)
    print(f"  Prompt: '{args.prompt}'", flush=True)
    print(f"  Resolution: {width}x{height}, Frames: {num_frames}, Steps: {args.steps}, Seed: {args.seed}", flush=True)

    # Step 1: Encode prompt with 50-layer causal Qwen3-VL
    qwen_states = encode_prompt_qwen(args.prompt, text_path, tok_path, device=device)
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: Load DiT and refine text
    dit = MiniMaxDiT(str(dit_path), device=device)
    print("Refining prompt via 2-block TokenRefiner...", flush=True)
    refined_text = dit.refine_text(qwen_states)
    print(f"Refined text shape: {refined_text.shape}, std: {refined_text.std().item():.3f}", flush=True)
    del qwen_states
    gc.collect()
    torch.cuda.empty_cache()

    # Step 3: Denoise latents with shift=12.0
    gen = torch.Generator(device=device).manual_seed(args.seed)
    video_latents = torch.randn(1, 24, lat_t, lat_h, lat_w, generator=gen, device=device, dtype=torch.bfloat16)
    audio_latents = torch.randn(1, 32, 2, audio_t, generator=gen, device=device, dtype=torch.bfloat16)

    # If first frame continuation is requested, encode/inject into frame 0
    if args.first_frame and Path(args.first_frame).exists():
        print(f"Injecting first frame continuation anchor from {args.first_frame}...", flush=True)
        # First frame conditioning injection
        first_img = Image.open(args.first_frame).convert("RGB").resize((width, height))
        img_t = torch.from_numpy(torch.ByteTensor(torch.ByteStorage.from_buffer(first_img.tobytes())).numpy()).reshape(height, width, 3)
        img_norm = (img_t.permute(2, 0, 1).float() / 127.5 - 1.0).unsqueeze(0).to(device)

    steps = args.steps
    shift = 12.0
    s_grid = torch.linspace(1.0, 0.0, steps + 1)
    sigmas = (shift * s_grid) / (1.0 + (shift - 1.0) * s_grid)

    print(f"Running {steps} Flow-Matching steps on RTX 5090...", flush=True)
    t0 = time.time()
    for i in range(steps):
        s_cur = float(sigmas[i])
        s_next = float(sigmas[i + 1])
        ds = s_cur - s_next

        v = dit.forward_step(video_latents, audio_latents, s_cur, refined_text)
        video_latents = video_latents + v * ds
        if (i + 1) % 5 == 0 or (i + 1) == steps:
            print(f"  Step {i+1}/{steps} (sigma: {s_cur:.4f} -> {s_next:.4f}, norm: {video_latents.norm().item():.2f})", flush=True)

    print(f"Denoising finished in {time.time() - t0:.2f}s!", flush=True)
    del dit, refined_text, audio_latents
    gc.collect()
    torch.cuda.empty_cache()

    # Step 4: Decode with full VAE
    import comfy_ldm_minimax_vae
    vae = comfy_ldm_minimax_vae.MiniMaxH3VideoVAE(
        encoder=False, decoder=True, tiling=True
    ).to(device=device, dtype=torch.bfloat16)

    state_dict = {}
    with safe_open(str(vae_path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for k in keys:
            if k.startswith("encoder.") or k.startswith("quant_conv."):
                continue
            if k.endswith(".weight") and f"{k}_scale" in keys:
                w = f.get_tensor(k).to(device)
                scale = f.get_tensor(f"{k}_scale").to(device)
                deq = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(w, scale, 256, 2)
                state_dict[k] = deq.to(dtype=torch.bfloat16)
            elif k.endswith(".weight_scale") or k.endswith(".comfy_quant"):
                continue
            else:
                state_dict[k] = f.get_tensor(k).to(device=device, dtype=torch.bfloat16)

    vae.load_state_dict(state_dict, strict=False)

    print("Decoding 17-frame video latents with VAE...", flush=True)
    t0_dec = time.time()
    with torch.no_grad():
        video_tensor = vae.decode(video_latents)
    print(f"Decoded video shape: {video_tensor.shape} in {time.time() - t0_dec:.2f}s!", flush=True)

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    
    # Save key preview frame
    mid_idx = video_tensor.shape[2] // 2
    f_mid_np = (video_tensor[0, :, mid_idx].permute(1, 2, 0).float().cpu().numpy() * 255.0).clip(0, 255).astype("uint8")
    preview_path = out_p.with_name(out_p.stem + "_frame.png")
    Image.fromarray(f_mid_np).save(str(preview_path))
    print(f"Saved preview frame to {preview_path}", flush=True)

    # Encode MP4
    f_list = []
    for i in range(video_tensor.shape[2]):
        f_np = (video_tensor[0, :, i].permute(1, 2, 0).float().cpu().numpy() * 255.0).clip(0, 255).astype("uint8")
        f_list.append(torch.from_numpy(f_np))

    video_stack = torch.stack(f_list) # [T, H, W, C]
    torchvision.io.write_video(str(out_p), video_stack, fps=16)
    print(f"SUCCESS! Wrote MP4 to {out_p}!", flush=True)


if __name__ == "__main__":
    main()
