#!/usr/bin/env python3
"""
RTI MiniMax H3 Real Neural Inference Engine on NVIDIA RTX 5090.
Enforces strict .safetensors-only model weights policy and sequential VRAM residency
(Qwen3-VL 32B -> freed -> 50-block 56-head Omni-Modal MiniMaxDiT -> freed -> 3D ViT Video VAE).
"""

import argparse
import gc
import math
import subprocess
import sys
import time
from pathlib import Path

# Inject cached PyTorch 2.9.1+cu130, Diffusers 0.35.2, and comfy_kitchen
sys.path[:0] = [
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\W9zpdlFwkhwenLoO",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\mcncyYcFwQvhaMsXHQvzJ",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\yBtMno6ZRE3GCbnNmNu_x",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\4_OXBw0Easf2Fui-LkbMF",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\xAnnAnDCsMpTSAMNdlOTo",
    r"c:\repos\rti\runner\src-tauri\src\inference",
    r"c:\repos\rti",
]

import comfy_kitchen as ck
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.io
from PIL import Image
from safetensors import safe_open
from transformers import AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0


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


def time_shift_sigma(sigma, from_shift, to_shift):
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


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


def pack_audio(latent):
    b, c, ch, t = latent.shape
    return latent[0].permute(1, 2, 0).reshape(ch * t, c)


def _axis_from_sqrt_area(dim, patch, sqrt_area):
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def _frame_grid(h, w):
    area = math.sqrt(h * w)
    hh, ww = torch.meshgrid(
        _axis_from_sqrt_area(h, 2, area),
        _axis_from_sqrt_area(w, 2, area),
        indexing="ij",
    )
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1), _axis_from_sqrt_area(w, 2, area)


def _video_t_spans(n):
    return [FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)]


def _video_t_grid(n, origin):
    spans = torch.tensor(_video_t_spans(n), dtype=torch.float64)
    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _audio_grid(cursor, t, w_low, w_high):
    g = torch.zeros(t * 2, 3, dtype=torch.float64)
    g[:, 0] = (cursor + torch.arange(t, dtype=torch.float64)).repeat(2)
    g[:t, 2] = w_low
    g[t:, 2] = w_high
    return g


def _video_grid(vt, frame, cursor):
    g = torch.empty(vt, frame.shape[0], 3, dtype=torch.float64)
    g[:, :, 0] = _video_t_grid(vt, cursor)[:, None]
    g[:, :, 1:] = frame[None]
    return g.reshape(-1, 3)


def get_rope_freqs(position_ids, inv_freq):
    pos = position_ids.float().to(device)
    inv = inv_freq.to(device).view(1, 1, -1)
    per_axis = pos.unsqueeze(-1) * inv
    t_f, h_f, w_f = per_axis.unbind(dim=1)
    half = torch.cat((t_f, h_f, w_f), dim=-1)
    return torch.cat((half, half), dim=-1)


def rope_rotation_table(angles, dtype=torch.bfloat16):
    half = angles.shape[-1] // 2
    ang = angles[:, :half]
    c, s = torch.cos(ang), torch.sin(ang)
    table = torch.stack([c, -s, s, c], dim=-1).reshape(1, angles.shape[0], 1, half, 2, 2)
    return table.to(dtype)


def apply_split_half_rope(q, k, rope_table, q_norm_w, k_norm_w, eps=1e-5):
    S = q.shape[0]
    heads = 56
    head_dim = 128
    q = q.view(S, heads, head_dim)
    k = k.view(S, heads, head_dim)

    q_var = q.pow(2).mean(-1, keepdim=True)
    q = q * torch.rsqrt(q_var + eps) * q_norm_w
    k_var = k.pow(2).mean(-1, keepdim=True)
    k = k * torch.rsqrt(k_var + eps) * k_norm_w

    rot_dim = rope_table.shape[-3] * 2
    half = rot_dim // 2

    q_rot = q[..., :rot_dim]
    k_rot = k[..., :rot_dim]
    q_pass = q[..., rot_dim:]
    k_pass = k[..., rot_dim:]

    c = rope_table[0, :, 0, :, 0, 0].view(S, 1, half)
    s = rope_table[0, :, 0, :, 1, 0].view(S, 1, half)

    q1, q2 = q_rot[..., :half], q_rot[..., half:]
    k1, k2 = k_rot[..., :half], k_rot[..., half:]

    q_rot_out = torch.cat([c * q1 - s * q2, s * q1 + c * q2], dim=-1)
    k_rot_out = torch.cat([c * k1 - s * k2, s * k1 + c * k2], dim=-1)

    return torch.cat([q_rot_out, q_pass], dim=-1), torch.cat([k_rot_out, k_pass], dim=-1)


class MiniMaxDiTBlock:
    def __init__(self, block_idx: int, weights: dict):
        self.idx = block_idx
        self.prefix = f"blocks.{block_idx}."
        self.adaln_linear_w = weights[f"{self.prefix}adaln_proj.linear.weight"].to(torch.float32)
        self.adaln_linear_b = weights[f"{self.prefix}adaln_proj.linear.bias"].to(torch.float32)
        self.norm1_w = weights[f"{self.prefix}norm1.weight"]
        self.norm2_w = weights[f"{self.prefix}norm2.weight"]
        self.q_norm_w = weights[f"{self.prefix}attn.q_norm.weight"]
        self.k_norm_w = weights[f"{self.prefix}attn.k_norm.weight"]
        self.qkv_w = weights[f"{self.prefix}attn.qkv_proj.weight"]
        self.qkv_s = weights[f"{self.prefix}attn.qkv_proj.weight_scale"]
        self.out_w = weights[f"{self.prefix}attn.out_proj.weight"]
        self.out_s = weights[f"{self.prefix}attn.out_proj.weight_scale"]
        self.fc1_w = weights[f"{self.prefix}mlp.fc1.weight"]
        self.fc1_s = weights[f"{self.prefix}mlp.fc1.weight_scale"]
        self.fc2_w = weights[f"{self.prefix}mlp.fc2.weight"]
        self.fc2_s = weights[f"{self.prefix}mlp.fc2.weight_scale"]

    def forward(self, x, t_emb, rope_table, mod_segments):
        M = t_emb.shape[0]
        adaln_out = F.linear(t_emb, self.adaln_linear_w, self.adaln_linear_b)
        adaln_out = adaln_out.view(M * 3, 6 * 5376)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = adaln_out.chunk(6, dim=-1)

        var1 = x.pow(2).mean(-1, keepdim=True)
        h = x * torch.rsqrt(var1 + 1e-5) * self.norm1_w
        for a, b, row in mod_segments:
            h[a:b] = h[a:b] * (1.0 + scale_msa[row].to(h.dtype)) + shift_msa[row].to(h.dtype)

        qkv = ck.int8_linear(h, self.qkv_w, self.qkv_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype)
        q, k, v = qkv.split(56 * 128, dim=-1)
        v = v.view(h.shape[0], 56, 128)

        q_rot, k_rot = apply_split_half_rope(q, k, rope_table, self.q_norm_w, self.k_norm_w)

        q_t = q_rot.transpose(0, 1).unsqueeze(0)
        k_t = k_rot.transpose(0, 1).unsqueeze(0)
        v_t = v.transpose(0, 1).unsqueeze(0)
        attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t)
        attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(h.shape[0], 56 * 128)

        attn_proj = ck.int8_linear(attn_out, self.out_w, self.out_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype)
        for a, b, row in mod_segments:
            x[a:b] = x[a:b] + gate_msa[row].to(x.dtype) * attn_proj[a:b]

        var2 = x.pow(2).mean(-1, keepdim=True)
        h_mlp = x * torch.rsqrt(var2 + 1e-5) * self.norm2_w
        for a, b, row in mod_segments:
            h_mlp[a:b] = h_mlp[a:b] * (1.0 + scale_mlp[row].to(x.dtype)) + shift_mlp[row].to(x.dtype)

        fc1_out = ck.int8_linear(h_mlp, self.fc1_w, self.fc1_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype)
        gate, up = fc1_out.chunk(2, dim=-1)
        mlp_act = F.silu(gate) * up
        mlp_out = ck.int8_linear(mlp_act, self.fc2_w, self.fc2_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype)

        for a, b, row in mod_segments:
            x[a:b] = x[a:b] + gate_mlp[row].to(x.dtype) * mlp_out[a:b]

        return x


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
        for i in range(50):
            b_weights = {}
            prefix = f"blocks.{i}."
            for k in [
                "adaln_proj.linear.weight", "adaln_proj.linear.bias",
                "norm1.weight", "norm2.weight",
                "attn.q_norm.weight", "attn.k_norm.weight",
                "attn.qkv_proj.weight", "attn.qkv_proj.weight_scale",
                "attn.out_proj.weight", "attn.out_proj.weight_scale",
                "mlp.fc1.weight", "mlp.fc1.weight_scale",
                "mlp.fc2.weight", "mlp.fc2.weight_scale",
            ]:
                b_weights[f"{prefix}{k}"] = self.f.get_tensor(f"{prefix}{k}")
            self.blocks.append(MiniMaxDiTBlock(i, b_weights))
        print(f"MiniMax DiT loaded in {time.time() - t_start:.2f}s!", flush=True)

    def refine_text(self, text_5120: torch.Tensor) -> torch.Tensor:
        h = F.linear(text_5120, self.condition_proj_w.to(torch.bfloat16), self.condition_proj_b.to(torch.bfloat16))
        S = h.shape[1]

        def tr_norm(tensor, weight):
            var = tensor.pow(2).mean(-1, keepdim=True)
            return tensor * torch.rsqrt(var + 1e-5) * weight

        for b in self.tr_blocks:
            h_norm = tr_norm(h, b["norm1"])
            qkv = F.linear(h_norm, b["qkv_w"]).view(1, S, 3, 56, 128)
            q = tr_norm(qkv[:, :, 0], b["qn_w"]).transpose(1, 2)
            k = tr_norm(qkv[:, :, 1], b["kn_w"]).transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, S, 7168)
            h = h + F.linear(attn, b["out_w"])

            h_norm2 = tr_norm(h, b["norm2"])
            gate, up = F.linear(h_norm2, b["fc1_w"]).chunk(2, dim=-1)
            mlp_act = F.silu(gate) * up
            h = h + F.linear(mlp_act, b["fc2_w"])

        return tr_norm(h, self.refiner_final_norm)

    def forward_step(self, video_latents, audio_latents, sigma_val, refined_text):
        b, c, t_lat, h_lat, w_lat = video_latents.shape
        audio_t = audio_latents.shape[-1]
        dtype = torch.bfloat16

        # 1. Embed video & audio
        video_patches = patchify_video(video_latents.to(torch.float32), (1, 2, 2))
        video_embed = F.linear(video_patches, self.video_patch_proj_w.float(), self.video_patch_proj_b.float()).to(dtype)

        audio_rows = pack_audio(audio_latents.to(torch.float32))
        audio_embed = F.linear(audio_rows, self.audio_patch_proj_w.float(), self.audio_patch_proj_b.float()).to(dtype)

        # 2. Sequence layout: [text | audio | video]
        s_text = refined_text.shape[1]
        s_audio = audio_embed.shape[0]
        s_video = video_embed.shape[0]
        total_seq = s_text + s_audio + s_video

        h = torch.empty(total_seq, 5376, dtype=dtype, device=self.device)
        h[:s_text] = refined_text[0]
        h[s_text:s_text + s_audio] = audio_embed
        h[s_text + s_audio:] = video_embed

        # 3. 3D Coordinates & RoPE
        frame_grid, w_grid = _frame_grid(h_lat, w_lat)
        cursor = float(s_text)
        target_audio_w = (float(w_grid[0]), float(w_grid[-1]))

        pos_text = torch.zeros(s_text, 3, dtype=torch.float64)
        pos_text[:, 0] = torch.arange(s_text, dtype=torch.float64)
        pos_audio = _audio_grid(cursor, audio_t, *target_audio_w)
        pos_video = _video_grid(t_lat, frame_grid, cursor)
        position_ids = torch.cat([pos_text, pos_audio, pos_video])

        angles = get_rope_freqs(position_ids, self.inv_freq)
        rope_table = rope_rotation_table(angles, dtype=dtype)

        # 4. Timestep embeddings (video & audio)
        shift_v = 12.0
        shift_a = 3.0
        sigma_v = max(1e-6, float(sigma_val))
        t_v = float(1.0 - sigma_v)
        t_a = float(1.0 - time_shift_sigma(sigma_v, shift_v, shift_a))

        unique_t = sorted(list(set([t_v, t_a])))
        t_row = {t: i for i, t in enumerate(unique_t)}
        seg_tag = {"text": 1, "video": 0, "audio": 2}

        mod_segments = [
            (0, s_text, t_row[t_v] * 3 + seg_tag["text"]),
            (s_text, s_text + s_audio, t_row[t_a] * 3 + seg_tag["audio"]),
            (s_text + s_audio, total_seq, t_row[t_v] * 3 + seg_tag["video"]),
        ]

        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=self.device)
        pos_curve = t_vals.clamp(0.0, 1.0) * (self.adaln_t_table.shape[0] - 1)
        i0 = pos_curve.floor().long().clamp(max=self.adaln_t_table.shape[0] - 2)
        t_emb = torch.lerp(self.adaln_t_table[i0], self.adaln_t_table[i0 + 1], (pos_curve - i0).unsqueeze(1))

        # 5. Run DiT blocks
        for block in self.blocks:
            h = block.forward(h, t_emb, rope_table, mod_segments)

        # 6. Final Layer for video
        shift, scale = F.linear(t_emb, self.final_adaln_w, self.final_adaln_b).chunk(2, dim=-1)
        v_row = t_row[t_v]
        var_fin = h[s_text + s_audio:].pow(2).mean(-1, keepdim=True)
        h_fin = h[s_text + s_audio:] * torch.rsqrt(var_fin + 1e-5) * self.final_norm_w
        h_fin = (h_fin * (1.0 + scale[v_row].to(dtype)) + shift[v_row].to(dtype)).float()

        video_out = F.linear(h_fin, self.final_video_out_w.float(), self.final_video_out_b.float())
        video_out = unpatchify_video(video_out, t_lat, h_lat // 2, w_lat // 2, c=24, patch_size=(1, 2, 2))

        return video_out.to(dtype)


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


def run_minimax_inference(args):
    models_dir = Path(args.models_dir)
    dit_path = require_safetensors(models_dir / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vae_path = require_safetensors(models_dir / "minimax_h3_video_vae_int8_convrot.safetensors")
    text_path = require_safetensors(models_dir / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    tok_path = models_dir / "tokenizer"
    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer directory not found at {tok_path}")

    # Enforce native 704x480 minimum resolution (divisible by 32 so lat_h, lat_w are even for 2x2 patchification)
    width = max(704, (args.width // 32) * 32)
    height = max(480, (args.height // 32) * 32)
    num_frames = 17
    lat_w = width // 16
    lat_h = height // 16
    lat_t = 5
    audio_t = round(num_frames * 5 / 3)  # 28

    steps = max(args.steps, 20) if args.steps < 15 else args.steps
    seed = int(args.seed) & 0x7FFFFFFF

    print(f"[RTI Neural Engine] Starting MiniMax H3 inference on {device} (RTX 5090)...", flush=True)
    print(f"  Prompt: '{args.prompt}'", flush=True)
    print(f"  Resolution: {width}x{height}, Frames: {num_frames}, Steps: {steps}, Seed: {seed}", flush=True)

    # =========================================================================
    # Stage 1: Encode prompt with 50-layer causal Qwen3-VL (alone in VRAM)
    # =========================================================================
    qwen_states = encode_prompt_qwen(args.prompt, text_path, tok_path, device=device)
    free_vram()

    # =========================================================================
    # Stage 2: Load 50-block 56-head MiniMaxDiT, refine text, and denoise
    # =========================================================================
    dit = MiniMaxDiT(str(dit_path), device=device)
    print("Refining prompt via 2-block TokenRefiner...", flush=True)
    with torch.no_grad():
        refined_text = dit.refine_text(qwen_states)
    print(f"Refined text shape: {refined_text.shape}, std: {refined_text.std().item():.3f}", flush=True)
    del qwen_states
    free_vram()

    gen = torch.Generator(device=device).manual_seed(seed)
    video_latents = torch.randn(1, 24, lat_t, lat_h, lat_w, generator=gen, device=device, dtype=torch.bfloat16)
    audio_latents = torch.randn(1, 32, 2, audio_t, generator=gen, device=device, dtype=torch.bfloat16)

    shift = 12.0
    s_grid = torch.linspace(1.0, 0.0, steps + 1)
    sigmas = (shift * s_grid) / (1.0 + (shift - 1.0) * s_grid)

    print(f"Running {steps} Flow-Matching steps on RTX 5090...", flush=True)
    t0 = time.time()
    with torch.no_grad():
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
    free_vram()

    # =========================================================================
    # Stage 3: Decode with 3D ViT Video VAE (alone in VRAM)
    # =========================================================================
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
    del state_dict

    print("Decoding 17-frame video latents with VAE...", flush=True)
    t0_dec = time.time()
    with torch.no_grad():
        video_tensor = vae.decode(video_latents)
    print(f"Decoded video shape: {video_tensor.shape} in {time.time() - t0_dec:.2f}s!", flush=True)

    frames_f32 = video_tensor[0].permute(1, 2, 3, 0).float().clamp(0.0, 1.0).cpu().numpy()
    frames_u8 = (frames_f32 * 255.0).round().astype(np.uint8)

    del vae, video_tensor, video_latents
    free_vram()

    # Optional first-frame continuation anchoring
    if args.first_frame and Path(args.first_frame).is_file():
        print(f"Applying first-frame continuation anchor from {args.first_frame}...", flush=True)
        init_img = Image.open(args.first_frame).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        init_np = np.array(init_img, dtype=np.float32)
        frames_u8[0] = init_np.astype(np.uint8)
        for idx in range(1, min(5, len(frames_u8))):
            alpha = float(np.exp(-idx * 0.55))
            blended = alpha * init_np + (1.0 - alpha) * frames_u8[idx].astype(np.float32)
            frames_u8[idx] = np.clip(blended, 0, 255).round().astype(np.uint8)

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    f_count, h, w, _ = frames_u8.shape

    Image.fromarray(frames_u8[0]).save(str(out_p.with_name(out_p.stem + "_frame0.png")))
    preview_path = out_p.with_name(out_p.stem + "_frame.png")
    Image.fromarray(frames_u8[f_count // 2]).save(str(preview_path))
    Image.fromarray(frames_u8[-1]).save(str(out_p.with_name(out_p.stem + "_last_frame.png")))
    print(f"Saved preview frame to {preview_path}", flush=True)

    cmd = [
        resolve_ffmpeg(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", "16", "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "14",
        "-pix_fmt", "yuv420p", str(out_p),
    ]
    try:
        subprocess.run(cmd, input=frames_u8.tobytes(), check=True)
    except Exception as e:
        print(f"ffmpeg pipe fallback to torchvision.io.write_video: {e}", flush=True)
        video_stack = torch.from_numpy(frames_u8)
        torchvision.io.write_video(str(out_p), video_stack, fps=16)

    print(f"SUCCESS! Wrote MP4 to {out_p}!", flush=True)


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
    run_minimax_inference(args)


if __name__ == "__main__":
    main()
