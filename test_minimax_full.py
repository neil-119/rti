import sys, os, time, math, json, gc
from pathlib import Path

sys.path[:0] = [
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\W9zpdlFwkhwenLoO",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\mcncyYcFwQvhaMsXHQvzJ",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\yBtMno6ZRE3GCbnNmNu_x",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\4_OXBw0Easf2Fui-LkbMF",
    r"c:\repos\rti\runner\src-tauri\src\inference",
]

import torch
import torch.nn.functional as F
import comfy_kitchen as ck
from safetensors import safe_open
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Model paths
MODELS_DIR = Path(r"c:\repos\rti\models\minimax-h3")
DIT_PATH = MODELS_DIR / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
VAE_PATH = MODELS_DIR / "minimax_h3_video_vae_int8_convrot.safetensors"
TEXT_PATH = MODELS_DIR / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
TOK_PATH = MODELS_DIR / "tokenizer"

def rms_norm(x, weight, eps=1e-5):
    var = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight

def get_rope_freqs(position_ids, inv_freq):
    # position_ids: [S, 3]
    pos = position_ids.float().to(device)
    inv = inv_freq.to(device).view(1, 1, -1)
    per_axis = pos.unsqueeze(-1) * inv # [S, 3, 16]
    t_f, h_f, w_f = per_axis.unbind(dim=1)
    half = torch.cat((t_f, h_f, w_f), dim=-1) # [S, 48]
    return torch.cat((half, half), dim=-1) # [S, 96]

def rope_rotation_table(angles, dtype=torch.bfloat16):
    half = angles.shape[-1] // 2
    ang = angles[:, :half]
    c, s = torch.cos(ang), torch.sin(ang)
    table = torch.stack([c, -s, s, c], dim=-1).reshape(1, angles.shape[0], 1, half, 2, 2)
    return table.to(dtype)

def apply_split_half_rope(q, k, rope_table, q_norm_w, k_norm_w, eps=1e-5):
    # q, k: [1, S, heads, head_dim]
    S = q.shape[1]
    heads = q.shape[2]
    head_dim = q.shape[3]
    # per-head RMSNorm
    q = rms_norm(q, q_norm_w, eps=eps)
    k = rms_norm(k, k_norm_w, eps=eps)
    
    rot_dim = rope_table.shape[-3] * 2 # 96
    half = rot_dim // 2 # 48
    
    q_rot = q[..., :rot_dim]
    k_rot = k[..., :rot_dim]
    q_pass = q[..., rot_dim:]
    k_pass = k[..., rot_dim:]
    
    # rotation
    c = rope_table[0, :, 0, :, 0, 0].view(1, S, 1, half)
    s = rope_table[0, :, 0, :, 1, 0].view(1, S, 1, half)
    
    q1, q2 = q_rot[..., :half], q_rot[..., half:]
    k1, k2 = k_rot[..., :half], k_rot[..., half:]
    
    q_rot_out = torch.cat([c * q1 - s * q2, s * q1 + c * q2], dim=-1)
    k_rot_out = torch.cat([c * k1 - s * k2, s * k1 + c * k2], dim=-1)
    
    q_out = torch.cat([q_rot_out, q_pass], dim=-1)[0] # [S, heads, head_dim]
    k_out = torch.cat([k_rot_out, k_pass], dim=-1)[0]
    return q_out, k_out

print("Helper functions defined successfully!")
