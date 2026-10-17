import torch
import comfy_kitchen as ck

def rms_rope_split_half(q, k, rotary_pos_emb, qk_norm_scale=None, epsilon=1e-5, rot_dim=None):
    # 1. Per-head RMSNorm on query and key
    q_var = q.pow(2).mean(-1, keepdim=True)
    q = q * torch.rsqrt(q_var + epsilon)
    k_var = k.pow(2).mean(-1, keepdim=True)
    k = k * torch.rsqrt(k_var + epsilon)
    if qk_norm_scale is not None:
        q = q * qk_norm_scale
        k = k * qk_norm_scale

    # 2. Split-half RoPE
    if rot_dim is None:
        rot_dim = rotary_pos_emb.shape[-3] * 2
    half = rot_dim // 2

    q_rot = q[..., :rot_dim]
    k_rot = k[..., :rot_dim]
    q_pass = q[..., rot_dim:]
    k_pass = k[..., rot_dim:]

    q1, q2 = q_rot[..., :half], q_rot[..., half:]
    k1, k2 = k_rot[..., :half], k_rot[..., half:]

    c = rotary_pos_emb[..., 0, 0]
    s = rotary_pos_emb[..., 1, 0]

    q_rot_out = torch.cat([c * q1 - s * q2, s * q1 + c * q2], dim=-1)
    k_rot_out = torch.cat([c * k1 - s * k2, s * k1 + c * k2], dim=-1)

    q_out = torch.cat([q_rot_out, q_pass], dim=-1)
    k_out = torch.cat([k_rot_out, k_pass], dim=-1)
    return q_out, k_out

rms_rope_split_half_ = rms_rope_split_half

# Attach to ck module as well
ck.rms_rope_split_half = rms_rope_split_half
ck.rms_rope_split_half_ = rms_rope_split_half

class QuantOps:
    ck = ck

