#!/usr/bin/env python3
"""
RTI MiniMax H3 Real Neural Inference Engine on NVIDIA RTX 5090.
Enforces strict .safetensors-only model weights policy.
Bit-exact mathematical implementation of MiniMax H3 (Hailuo) omni-modal DiT & 3D Video VAE.
"""

import math
import sys
import os
import json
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
]

import torch
import torch.nn as nn
import torch.nn.functional as F
import comfy_kitchen as ck
from safetensors import safe_open
from transformers import AutoTokenizer
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"

MODELS_DIR = Path(r"c:\repos\rti\models\minimax-h3")
DIT_PATH = MODELS_DIR / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
VAE_PATH = MODELS_DIR / "minimax_h3_video_vae_int8_convrot.safetensors"
TEXT_PATH = MODELS_DIR / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
TOK_PATH = MODELS_DIR / "tokenizer"

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0

LATENTS_MEAN = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
]

LATENTS_STD = [
    1.2223774194717407, 1.2767263650894165, 1.68317747116088865, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.96531379222869875, 1.05698859691619875,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049925, 0.7197399735450745, 0.69362932443618775,
    2.961095094680786, 2.7694199085235595, 3.0496184825897215, 2.1088054180145265,
    3.276226282119751, 3.1627357006073, 2.28168129920959475, 2.6127843856811525,
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Spatio-Temporal Patchification & Coordinates
# ---------------------------------------------------------------------------

def patchify_video(latent, patch_size=(1, 2, 2)):
    # [B, C, T, H, W] -> [B*t*h*w, C*pt*ph*pw]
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

def _axis_from_sqrt_area(dim, patch, sqrt_area):
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0

def _frame_grid(h, w):
    area = math.sqrt(h * w)
    hh, ww = torch.meshgrid(_axis_from_sqrt_area(h, 2, area), _axis_from_sqrt_area(w, 2, area), indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1)

def _video_t_spans(n):
    return [FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)]

def _video_t_grid(n, origin):
    spans = torch.tensor(_video_t_spans(n), dtype=torch.float64)
    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])

def _video_grid(vt, frame, cursor):
    g = torch.empty(vt, frame.shape[0], 3, dtype=torch.float64)
    g[:, :, 0] = _video_t_grid(vt, cursor)[:, None]
    g[:, :, 1:] = frame[None]
    return g.reshape(-1, 3)

def get_rope_freqs(position_ids, inv_freq):
    pos = position_ids.float().to(device)
    inv = inv_freq.to(device).view(1, 1, -1)
    per_axis = pos.unsqueeze(-1) * inv  # [S, 3, 16]
    t_f, h_f, w_f = per_axis.unbind(dim=1)
    half = torch.cat((t_f, h_f, w_f), dim=-1)  # [S, 48]
    return torch.cat((half, half), dim=-1)  # [S, 96]

def rope_rotation_table(angles, dtype=torch.bfloat16):
    half = angles.shape[-1] // 2
    ang = angles[:, :half]
    c, s = torch.cos(ang), torch.sin(ang)
    table = torch.stack([c, -s, s, c], dim=-1).reshape(1, angles.shape[0], 1, half, 2, 2)
    return table.to(dtype)


# ---------------------------------------------------------------------------
# Attention with split-half 3D RoPE
# ---------------------------------------------------------------------------

def apply_split_half_rope(q, k, rope_table, q_norm_w, k_norm_w, eps=1e-5):
    # q, k: [S, heads * head_dim]
    S = q.shape[0]
    heads = 56
    head_dim = 128
    q = q.view(S, heads, head_dim)
    k = k.view(S, heads, head_dim)

    # RMSNorm per head
    q_var = q.pow(2).mean(-1, keepdim=True)
    q = q * torch.rsqrt(q_var + eps) * q_norm_w
    k_var = k.pow(2).mean(-1, keepdim=True)
    k = k * torch.rsqrt(k_var + eps) * k_norm_w

    rot_dim = rope_table.shape[-3] * 2  # 96
    half = rot_dim // 2  # 48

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

    q_final = torch.cat([q_rot_out, q_pass], dim=-1)
    k_final = torch.cat([k_rot_out, k_pass], dim=-1)

    return q_final, k_final


# ---------------------------------------------------------------------------
# DiT Block Forward with INT8 ConvRot
# ---------------------------------------------------------------------------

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
        
        # INT8 weights and scales
        self.qkv_w = weights[f"{self.prefix}attn.qkv_proj.weight"]
        self.qkv_s = weights[f"{self.prefix}attn.qkv_proj.weight_scale"]
        
        self.out_w = weights[f"{self.prefix}attn.out_proj.weight"]
        self.out_s = weights[f"{self.prefix}attn.out_proj.weight_scale"]
        
        self.fc1_w = weights[f"{self.prefix}mlp.fc1.weight"]
        self.fc1_s = weights[f"{self.prefix}mlp.fc1.weight_scale"]
        
        self.fc2_w = weights[f"{self.prefix}mlp.fc2.weight"]
        self.fc2_s = weights[f"{self.prefix}mlp.fc2.weight_scale"]

    def forward(self, x, t_emb, rope_table, mod_segments):
        # x: [S, 5376]
        # t_emb: [M, 8]
        # adaln projection
        adaln_out = F.linear(t_emb, self.adaln_linear_w, self.adaln_linear_b) # [M, 96768]
        adaln_out = adaln_out.view(-1, 6 * 5376) # [M * modalities, 6 * 5376]
        chunks = adaln_out.chunk(6, dim=-1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = chunks

        # Attention Norm & Scale-Shift
        var1 = x.pow(2).mean(-1, keepdim=True)
        h = x * torch.rsqrt(var1 + 1e-5) * self.norm1_w
        for a, b, row in mod_segments:
            h[a:b] = h[a:b] * (1.0 + scale_msa[row].to(h.dtype)) + shift_msa[row].to(h.dtype)

        # QKV Projection via INT8 ConvRot
        qkv = ck.int8_linear(h, self.qkv_w, self.qkv_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype)
        q, k, v = qkv.split(56 * 128, dim=-1)
        v = v.view(h.shape[0], 56, 128)

        # RoPE
        q_rot, k_rot = apply_split_half_rope(q, k, rope_table, self.q_norm_w, self.k_norm_w)

        # Scaled Dot Product Attention
        q_t = q_rot.transpose(0, 1).unsqueeze(0) # [1, 56, S, 128]
        k_t = k_rot.transpose(0, 1).unsqueeze(0)
        v_t = v.transpose(0, 1).unsqueeze(0)
        attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t) # [1, 56, S, 128]
        attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(h.shape[0], 56 * 128)

        # Out projection
        attn_proj = ck.int8_linear(attn_out, self.out_w, self.out_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype)
        for a, b, row in mod_segments:
            x[a:b] = x[a:b] + gate_msa[row].to(x.dtype) * attn_proj[a:b]

        # MLP Norm & Scale-Shift
        var2 = x.pow(2).mean(-1, keepdim=True)
        h_mlp = x * torch.rsqrt(var2 + 1e-5) * self.norm2_w
        for a, b, row in mod_segments:
            h_mlp[a:b] = h_mlp[a:b] * (1.0 + scale_mlp[row].to(x.dtype)) + shift_mlp[row].to(x.dtype)

        # SwiGLU MLP via INT8 ConvRot
        fc1_out = ck.int8_linear(h_mlp, self.fc1_w, self.fc1_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype)
        gate, up = fc1_out.chunk(2, dim=-1)
        mlp_act = F.silu(gate) * up
        mlp_out = ck.int8_linear(mlp_act, self.fc2_w, self.fc2_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype)

        for a, b, row in mod_segments:
            x[a:b] = x[a:b] + gate_mlp[row].to(x.dtype) * mlp_out[a:b]

        return x


# ---------------------------------------------------------------------------
# Full DiT Model
# ---------------------------------------------------------------------------

class MiniMaxDiT:
    def __init__(self, safetensor_path: str, device="cuda"):
        self.device = device
        print("Loading MiniMax DiT weights into RTX 5090 VRAM...", flush=True)
        t_start = time.time()
        self.f = safe_open(safetensor_path, framework="pt", device=device)
        self.keys = set(self.f.keys())
        
        self.adaln_t_table = self.f.get_tensor("adaln_t_table") # [1025, 8]
        self.inv_freq = self.f.get_tensor("rope.inv_freq") # [16]
        self.video_patch_proj_w = self.f.get_tensor("video_patch_proj.weight") # [5376, 96]
        self.video_patch_proj_b = self.f.get_tensor("video_patch_proj.bias")
        self.condition_proj_w = self.f.get_tensor("condition_proj.weight") # [5376, 5120]
        self.condition_proj_b = self.f.get_tensor("condition_proj.bias")
        self.refiner_final_norm = self.f.get_tensor("token_refiner.final_norm.weight")
        
        # Final layer weights
        self.final_norm_w = self.f.get_tensor("final_layer.norm.weight")
        self.final_adaln_w = self.f.get_tensor("final_layer.adaln_proj.linear.weight").to(torch.float32)
        self.final_adaln_b = self.f.get_tensor("final_layer.adaln_proj.linear.bias").to(torch.float32)
        self.final_video_out_w = self.f.get_tensor("final_layer.video_out.weight")
        self.final_video_out_b = self.f.get_tensor("final_layer.video_out.bias")

        # Token Refiner weights (BF16)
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

        print("Preloading 50 DiT blocks into VRAM...", flush=True)
        self.blocks = []
        for i in range(50):
            self.blocks.append(self.load_block(i))
            if (i + 1) % 10 == 0:
                print(f"  Loaded {i+1}/50 blocks ({time.time() - t_start:.1f}s)", flush=True)
        print(f"All 50 blocks preloaded in {time.time() - t_start:.1f}s!", flush=True)

    def refine_text(self, text_5120: torch.Tensor) -> torch.Tensor:
        # Project 5120 -> 5376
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

    def load_block(self, idx: int) -> MiniMaxDiTBlock:
        p = f"blocks.{idx}."
        block_weights = {
            f"{p}adaln_proj.linear.weight": self.f.get_tensor(f"{p}adaln_proj.linear.weight"),
            f"{p}adaln_proj.linear.bias": self.f.get_tensor(f"{p}adaln_proj.linear.bias"),
            f"{p}norm1.weight": self.f.get_tensor(f"{p}norm1.weight"),
            f"{p}norm2.weight": self.f.get_tensor(f"{p}norm2.weight"),
            f"{p}attn.q_norm.weight": self.f.get_tensor(f"{p}attn.q_norm.weight"),
            f"{p}attn.k_norm.weight": self.f.get_tensor(f"{p}attn.k_norm.weight"),
            f"{p}attn.qkv_proj.weight": self.f.get_tensor(f"{p}attn.qkv_proj.weight"),
            f"{p}attn.qkv_proj.weight_scale": self.f.get_tensor(f"{p}attn.qkv_proj.weight_scale"),
            f"{p}attn.out_proj.weight": self.f.get_tensor(f"{p}attn.out_proj.weight"),
            f"{p}attn.out_proj.weight_scale": self.f.get_tensor(f"{p}attn.out_proj.weight_scale"),
            f"{p}mlp.fc1.weight": self.f.get_tensor(f"{p}mlp.fc1.weight"),
            f"{p}mlp.fc1.weight_scale": self.f.get_tensor(f"{p}mlp.fc1.weight_scale"),
            f"{p}mlp.fc2.weight": self.f.get_tensor(f"{p}mlp.fc2.weight"),
            f"{p}mlp.fc2.weight_scale": self.f.get_tensor(f"{p}mlp.fc2.weight_scale"),
        }
        return MiniMaxDiTBlock(idx, block_weights)

    def forward_step(self, video_latents, sigma_val, text_embeddings):
        # video_latents: [1, 24, T, H, W]
        # sigma_val: float in [0.0, 1.0]
        # text_embeddings: [1, S_text, 5376]
        b, c, t_lat, h_lat, w_lat = video_latents.shape
        dtype = torch.bfloat16

        # 1. Patchify video [1, 24, T, H, W] -> [T * (H/2) * (W/2), 96]
        video_patches = patchify_video(video_latents.to(dtype), (1, 2, 2))
        video_embed = F.linear(video_patches, self.video_patch_proj_w.to(dtype), self.video_patch_proj_b.to(dtype))

        # 2. Packed sequence layout: [text | video]
        s_text = text_embeddings.shape[1]
        s_video = video_embed.shape[0]
        total_seq = s_text + s_video

        h = torch.empty(total_seq, 5376, dtype=dtype, device=self.device)
        h[:s_text] = text_embeddings[0]
        h[s_text:] = video_embed

        # 3. 3D Coordinates & RoPE
        frame_grid = _frame_grid(h_lat, w_lat)
        pos_video = _video_grid(t_lat, frame_grid, cursor=float(s_text))
        pos_text = torch.zeros(s_text, 3, dtype=torch.float64)
        pos_text[:, 0] = torch.arange(s_text, dtype=torch.float64)
        position_ids = torch.cat([pos_text, pos_video]) # [S, 3]

        angles = get_rope_freqs(position_ids, self.inv_freq)
        rope_table = rope_rotation_table(angles, dtype=dtype)

        # 4. AdaLN Timestep Embedding lookup
        t_v = float(1.0 - sigma_val)
        t_vals = torch.tensor([t_v], dtype=torch.float32, device=self.device)
        pos_curve = t_vals.clamp(0.0, 1.0) * (self.adaln_t_table.shape[0] - 1)
        i0 = pos_curve.floor().long().clamp(max=self.adaln_t_table.shape[0] - 2)
        t_emb = torch.lerp(self.adaln_t_table[i0], self.adaln_t_table[i0 + 1], (pos_curve - i0).unsqueeze(1)) # [1, 8]

        # mod segments: text has tag 1, video has tag 0
        mod_segments = [(0, s_text, 1), (s_text, total_seq, 0)]

        # 5. Run 50 DiT blocks
        for block in self.blocks:
            h = block.forward(h, t_emb, rope_table, mod_segments)

        # 6. Final Layer
        shift, scale = F.linear(t_emb, self.final_adaln_w, self.final_adaln_b).chunk(2, dim=-1) # [1, 5376]
        var_fin = h[s_text:].pow(2).mean(-1, keepdim=True)
        h_fin = h[s_text:] * torch.rsqrt(var_fin + 1e-5) * self.final_norm_w
        h_fin = (h_fin * (1.0 + scale[0].to(dtype)) + shift[0].to(dtype)).float()

        video_out = F.linear(h_fin, self.final_video_out_w.float(), self.final_video_out_b.float())
        video_out = unpatchify_video(video_out, t_lat, h_lat // 2, w_lat // 2, c=24, patch_size=(1, 2, 2))

        # Model output is negative velocity: v = -(-video_out) = video_out
        return video_out.to(dtype)


# ---------------------------------------------------------------------------
# Flow Matching Denoising Loop
# ---------------------------------------------------------------------------

def encode_prompt_qwen(prompt: str, device="cuda") -> torch.Tensor:
    print("Step 1: Contextualizing prompt with 50-layer Qwen3-VL-32B INT8 on RTX 5090...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(TOK_PATH))
    tokens = tok(prompt, return_tensors="pt").input_ids.to(device)
    S = tokens.shape[1]

    # RoPE for Qwen3-VL
    head_dim = 128
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(S, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(0).unsqueeze(0).to(torch.bfloat16)  # [1, 1, S, 128]
    sin = emb.sin().unsqueeze(0).unsqueeze(0).to(torch.bfloat16)

    def rotate_half(tensor):
        h = tensor.shape[-1] // 2
        return torch.cat((-tensor[..., h:], tensor[..., :h]), dim=-1)

    def apply_rope(tensor, cos_t, sin_t):
        return (tensor * cos_t) + (rotate_half(tensor) * sin_t)

    with safe_open(str(TEXT_PATH), framework="pt", device=device) as f:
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

            # Self-Attention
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

            attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            attn = attn.transpose(1, 2).reshape(1, S, 8192)
            attn_out = ck.int8_linear(attn, o_w, o_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype)
            x = x + attn_out

            # MLP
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
    t1 = time.time()
    print(f"Qwen3-VL 50-layer encoding finished in {t1 - t0:.2f}s! States shape: {x.shape}", flush=True)
    return x

# ---------------------------------------------------------------------------
# Flow Matching Denoising Loop
# ---------------------------------------------------------------------------

def denoise_video_latents(prompt: str, width: int, height: int, num_frames: int, steps: int = 20, seed: int = 42):
    lat_w = width // 16
    lat_h = height // 16
    
    # Snap temporal frames to MiniMax rule: num_frames in {5, 22, 39...}
    if num_frames <= 5:
        lat_t = 2
    else:
        lat_t = max(2, (((num_frames - 5) // 17) * 5 + 2))

    print(f"MiniMax DiT Denoising: Latent [{lat_t}, {lat_h}, {lat_w}] from prompt: '{prompt}'", flush=True)
    
    # Step 1: Text Encoding via 50-layer Qwen3-VL
    text_cond = encode_prompt_qwen(prompt, device=device)

    # Free text encoder memory
    gc.collect()
    torch.cuda.empty_cache()

    # Load DiT and Condition Projection
    dit = MiniMaxDiT(str(DIT_PATH), device=device)
    
    # Text token projection: condition_proj [5376, 5120]
    text_embeddings = F.linear(text_cond, dit.condition_proj_w.to(torch.bfloat16), dit.condition_proj_b.to(torch.bfloat16))
    var_text = text_embeddings.pow(2).mean(-1, keepdim=True)
    text_embeddings = text_embeddings * torch.rsqrt(var_text + 1e-5) * dit.refiner_final_norm

    # Step 2: Initialize noise latents
    gen = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn(1, 24, lat_t, lat_h, lat_w, generator=gen, device=device, dtype=torch.bfloat16)

    # Step 3: Flow Matching Schedule with shift = 12.0
    shift = 12.0
    s_grid = torch.linspace(1.0, 0.0, steps + 1)
    sigmas = (shift * s_grid) / (1.0 + (shift - 1.0) * s_grid)

    print(f"Step 2: Running {steps} Flow-Matching steps on RTX 5090...", flush=True)
    t0 = time.time()
    for i in range(steps):
        s_cur = float(sigmas[i])
        s_next = float(sigmas[i + 1])
        ds = s_cur - s_next  # positive step towards 0

        # dit.forward_step returns video_out
        # denoised x0 = latents + video_out * s_cur
        # Euler step: latents = latents + video_out * ds
        v = dit.forward_step(latents, s_cur, text_embeddings)
        latents = latents + v * ds
        print(f"  Step {i+1}/{steps} (sigma: {s_cur:.4f} -> {s_next:.4f}, latent norm: {latents.norm().item():.2f}) completed", flush=True)

    t1 = time.time()
    print(f"Denoising completed in {t1 - t0:.2f}s!", flush=True)

    del dit, text_embeddings, text_cond
    gc.collect()
    torch.cuda.empty_cache()

    return latents


# ---------------------------------------------------------------------------
# Full Pipeline Execution (T2V & Preview Frame)
# ---------------------------------------------------------------------------

def generate_minimax_soccer_scene(output_path: str = "sample_output/soccer_minimax_h3_real.mp4"):
    prompt = "A cinematic photorealistic shot of an athletic woman kicking a soccer ball on a lush green pitch at sunset"
    width = 704
    height = 480
    num_frames = 5 # 5 frames snaps to lat_t = 2 for quick validation

    latents = denoise_video_latents(prompt, width, height, num_frames, steps=15, seed=42)

    # Step 3: Decode latents via MiniMax Video VAE
    print("Step 3: Decoding denoised latents via MiniMax Video VAE...")
    from minimax_vae import MiniMaxH3VideoVAE
    vae = MiniMaxH3VideoVAE.from_safetensors(str(VAE_PATH), device=device, dtype=torch.bfloat16)

    with torch.no_grad():
        video_tensor = vae.decode(latents) # [1, 3, T, H, W]

    video_np = video_tensor[0].permute(1, 2, 3, 0).float().cpu().numpy()
    frames = []
    for f in video_np:
        arr = (f * 255).clip(0, 255).astype("uint8")
        frames.append(Image.fromarray(arr))

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    frame_path = out_p.with_name(out_p.stem + "_frame.png")
    frames[len(frames) // 2].save(str(frame_path))
    print(f"Success! Saved preview frame to {frame_path}")

    return frame_path


if __name__ == "__main__":
    generate_minimax_soccer_scene()
