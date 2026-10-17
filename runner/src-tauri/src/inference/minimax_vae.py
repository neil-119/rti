#!/usr/bin/env python3
"""
RTI MiniMax H3 3D ViT Video VAE Decoder.
Enforces strict .safetensors-only model weights policy.
Decodes 24-channel latents to full-resolution 24-fps RGB video on NVIDIA RTX 5090.
"""

import math
import sys
from pathlib import Path

# Inject cached dependencies
sys.path[:0] = [
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\W9zpdlFwkhwenLoO",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\mcncyYcFwQvhaMsXHQvzJ",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\yBtMno6ZRE3GCbnNmNu_x",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\4_OXBw0Easf2Fui-LkbMF",
]

import torch
import torch.nn as nn
import torch.nn.functional as F
import comfy_kitchen as ck
from safetensors import safe_open

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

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


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        normed = x * torch.rsqrt(variance + self.eps)
        if self.weight is not None:
            normed = normed * self.weight
        return normed


def create_token_ids(patch_dims, device, dtype):
    coords_list = []
    for dim_size in patch_dims:
        coords = torch.arange(0.5, dim_size, dtype=dtype, device=device)
        coords = coords / dim_size
        coords = 2.0 * coords - 1.0
        coords_list.append(coords)
    coords = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1)
    return coords.flatten(0, len(patch_dims) - 1).unsqueeze(0)


class RotaryEmbeddingND(nn.Module):
    def __init__(self, dim, rotary_base=100.0, n_dim=3):
        super().__init__()
        self.n_dim = n_dim
        self.angle_scale = 2.0 * math.pi
        inv_freq = 1 / rotary_base ** torch.arange(0, 1, 2 * n_dim / dim, dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, img_ids):
        angles = (
            self.angle_scale
            * img_ids[:, :, :, None].float()
            * self.inv_freq.to(img_ids.device)[None, None, None, :]
        )
        angles = angles.flatten(2, 3)
        c, s = torch.cos(angles), torch.sin(angles)
        table = torch.stack([c, -s, s, c], dim=-1).reshape(*angles.shape[:2], 1, angles.shape[-1], 2, 2)
        return table.to(img_ids.dtype)


def apply_rope(x: torch.Tensor, rotary_pos_emb: torch.Tensor, rot_dim: int) -> torch.Tensor:
    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    half = rot_dim // 2
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    c = rotary_pos_emb[..., 0, 0]
    s = rotary_pos_emb[..., 1, 0]
    out1 = c * x1 - s * x2
    out2 = s * x1 + c * x2
    x_rotated = torch.cat([out1, out2], dim=-1)
    return torch.cat([x_rotated, x_pass], dim=-1)


class Attention(nn.Module):
    def __init__(self, heads=32, dim_head=64, eps=1e-5):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        dim = heads * dim_head
        self.norm_q = RMSNorm(dim_head, eps=eps, elementwise_affine=False)
        self.norm_k = RMSNorm(dim_head, eps=eps, elementwise_affine=False)
        self.to_qkv = nn.Linear(dim, dim * 3, bias=True)
        self.to_out = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor, rotary_pos_emb: torch.Tensor, pre_norm: RMSNorm, residual: torch.Tensor, residual_scale: torch.Tensor):
        B, S, C = x.shape
        x_norm = pre_norm(x)
        qkv = self.to_qkv(x_norm).view(B, S, 3, self.heads, self.dim_head)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        q = self.norm_q(q)
        k = self.norm_k(k)

        if rotary_pos_emb is not None:
            rot_dim = rotary_pos_emb.shape[-3] * 2
            q = apply_rope(q, rotary_pos_emb, rot_dim)
            k = apply_rope(k, rotary_pos_emb, rot_dim)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, S, C)
        out = torch.nan_to_num(out)
        out = self.to_out(out)
        return residual + out * residual_scale


class FeedForward(nn.Module):
    def __init__(self, dim=2048, mult=4):
        super().__init__()
        inner_dim = dim * mult
        self.w1 = nn.Linear(dim, inner_dim * 2, bias=True)
        self.w2 = nn.Linear(inner_dim, dim, bias=True)

    def forward(self, x: torch.Tensor, pre_norm: RMSNorm, residual: torch.Tensor, residual_scale: torch.Tensor):
        x_norm = pre_norm(x)
        h = self.w1(x_norm)
        gate, up = h.chunk(2, dim=-1)
        h = F.silu(gate) * up
        out = self.w2(h)
        return residual + out * residual_scale


class TransformerBlock(nn.Module):
    def __init__(self, heads=32, dim_head=64, eps=1e-5):
        super().__init__()
        dim = heads * dim_head
        self.norm1 = RMSNorm(dim, eps=eps, elementwise_affine=True)
        self.attn = Attention(heads=heads, dim_head=dim_head, eps=eps)
        self.scale1 = nn.Parameter(torch.ones(dim))
        self.norm2 = RMSNorm(dim, eps=eps, elementwise_affine=True)
        self.ff = FeedForward(dim=dim, mult=4)
        self.scale2 = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, rotary_pos_emb: torch.Tensor = None):
        x = self.attn(x, rotary_pos_emb, self.norm1, x, self.scale1)
        x = self.ff(x, self.norm2, x, self.scale2)
        return x


class ViT3DDecoder(nn.Module):
    def __init__(self, patch_size=16, patch_size_t=4, in_channels=24, out_channels=3, num_layers=36, heads=32, dim_head=64,
                 rope_theta=100.0, rope_dim_ratio=0.75, eps=1e-5, num_register_tokens=4):
        super().__init__()
        dim = heads * dim_head
        self.patch_size = patch_size
        self.patch_size_t = patch_size_t
        self.out_channels = out_channels
        self.num_register_tokens = num_register_tokens

        self.pos_embed = RotaryEmbeddingND(int(dim_head * rope_dim_ratio), rope_theta, n_dim=3)
        self.x_embedder = nn.Linear(in_channels, dim)
        self.register_tokens = nn.Parameter(torch.empty(1, num_register_tokens, dim))
        self.register_buffer("mask_token", torch.empty(1, 1, dim))

        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(heads=heads, dim_head=dim_head, eps=eps) for _ in range(num_layers)]
        )

        self.norm_out = nn.LayerNorm(dim, eps=eps)
        self.proj_out = nn.Linear(dim, out_channels * patch_size_t * patch_size * patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, latent_T, latent_H, latent_W = x.shape
        h = self.x_embedder(x.flatten(2).transpose(1, 2))

        num_patches = h.shape[1]
        num_suffix = 1 + self.num_register_tokens
        h = torch.cat([h, self.register_tokens.expand(B, -1, -1), torch.zeros_like(h[:, 0:1, :])], dim=1)

        img_ids = create_token_ids((latent_T, latent_H, latent_W), x.device, x.dtype).expand(B, -1, -1)
        suffix_ids = torch.zeros((B, num_suffix, 3), device=x.device, dtype=img_ids.dtype)
        img_ids = torch.cat([img_ids, suffix_ids], dim=1)

        rotary_pos_emb = self.pos_embed(img_ids)

        for block in self.transformer_blocks:
            h = block(h, rotary_pos_emb)

        output = self.proj_out(self.norm_out(h))
        output = output[:, :num_patches, :]

        output = output.view(
            B, latent_T, latent_H, latent_W,
            self.out_channels, self.patch_size_t, self.patch_size, self.patch_size,
        )
        output = output.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        output = output.reshape(
            B, self.out_channels,
            latent_T * self.patch_size_t,
            latent_H * self.patch_size,
            latent_W * self.patch_size,
        )
        return output


class MiniMaxH3VideoVAE(nn.Module):
    def __init__(self, num_layers=36, clip_length=17, token_drop=3, tile_size=256, tile_overlap_min=64, tiling=True):
        super().__init__()
        self.vae_ratio = 16
        self.vae_ratio_t = 4
        self.clip_length = clip_length
        self.token_drop = token_drop
        self.frame_pre_padding = (-clip_length) % self.vae_ratio_t  # 3
        self.tokens_chunk_size = math.ceil(clip_length / self.vae_ratio_t)  # 5
        self.token_overlap = (-token_drop) % self.tokens_chunk_size  # 2
        self.frame_overlap = max(self.token_overlap * self.vae_ratio_t - self.frame_pre_padding, 0)  # 5

        self.tiling = tiling
        self.tile_size = tile_size
        self.tile_overlap_min = tile_overlap_min

        self.post_quant_conv = nn.Conv3d(24, 24, 1)
        self.decoder = ViT3DDecoder(
            patch_size=self.vae_ratio,
            patch_size_t=self.vae_ratio_t,
            in_channels=24,
            out_channels=3,
            num_layers=num_layers,
        )
        self.register_buffer("latents_mean", torch.tensor(LATENTS_MEAN, dtype=torch.float32))
        self.register_buffer("latents_std", torch.tensor(LATENTS_STD, dtype=torch.float32))
        self.register_buffer("pixel_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1))
        self.register_buffer("pixel_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1))

    @classmethod
    def from_safetensors(cls, safetensors_path: str, device="cuda", dtype=torch.bfloat16):
        print(f"Loading MiniMax H3 Video VAE from {safetensors_path}...")
        model = cls().to(device=device, dtype=dtype)
        state_dict = {}

        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            keys = f.keys()
            for k in keys:
                if k.startswith("encoder.") or k.startswith("quant_conv."):
                    continue

                if k.endswith(".weight") and f"{k}_scale" in keys:
                    w = f.get_tensor(k).to(device)
                    scale = f.get_tensor(f"{k}_scale").to(device)
                    deq = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(w, scale, 256, 2)
                    state_dict[k] = deq.to(dtype=dtype)
                elif k.endswith(".weight_scale") or k.endswith(".comfy_quant"):
                    continue
                else:
                    t = f.get_tensor(k).to(device)
                    state_dict[k] = t.to(dtype=dtype)

        model.load_state_dict(state_dict, strict=False)
        return model

    def _decode_pixels(self, z):
        return self.decoder(self.post_quant_conv(z))

    def _finalize_pixels(self, part):
        part = part * self.pixel_std.to(device=part.device, dtype=torch.float32)
        return part.add_(self.pixel_mean.to(device=part.device, dtype=torch.float32)).clamp_(0.0, 1.0)

    def split_tiles(self, input_len):
        tile_size = self.tile_size
        if tile_size >= input_len:
            return [0], [input_len], []

        N = math.ceil(input_len / tile_size)
        while True:
            overlaps = [self.tile_overlap_min] * (N - 1)
            remaining = tile_size * N - sum(overlaps) - input_len
            if remaining < 0:
                N += 1
            else:
                break

        remaining_units = remaining // self.vae_ratio
        for i in range(remaining_units):
            overlaps[i % (N - 1)] += self.vae_ratio

        tile_start_idx = [0]
        for i in range(N - 1):
            tile_start_idx.append(tile_start_idx[-1] + tile_size - overlaps[i])

        return tile_start_idx, [tile_size] * N, overlaps

    def blend(self, a, b, blend_extent, dim):
        blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
        positions = torch.arange(blend_extent, device=b.device, dtype=b.dtype)
        weight_a = 1.0 - positions / blend_extent
        weight_b = positions / blend_extent

        shape = [1] * a.ndim
        shape[dim] = blend_extent
        weight_a = weight_a.view(shape)
        weight_b = weight_b.view(shape)

        slice_a = [slice(None)] * a.ndim
        slice_a[dim] = slice(-blend_extent, None)
        slice_b = [slice(None)] * b.ndim
        slice_b[dim] = slice(0, blend_extent)

        blended = a[tuple(slice_a)] * weight_a + b[tuple(slice_b)] * weight_b
        if blend_extent < b.shape[dim]:
            slice_b_rest = [slice(None)] * b.ndim
            slice_b_rest[dim] = slice(blend_extent, None)
            return torch.cat([blended, b[tuple(slice_b_rest)]], dim=dim)
        return blended

    def _decode_tile_row(self, z_row, x_idx, x_len):
        batch = 4
        slices = [z_row[..., j_pos // self.vae_ratio:(j_pos + j_len) // self.vae_ratio] for j_pos, j_len in zip(x_idx, x_len)]
        for k in range(0, len(slices), batch):
            group = slices[k:k + batch]
            yield from self._decode_pixels(torch.cat(group)).chunk(len(group))

    def tiled_decode(self, z, frames=slice(None)):
        height, width = z.shape[-2] * self.vae_ratio, z.shape[-1] * self.vae_ratio
        y_idx, y_len, y_overlap = self.split_tiles(height)
        x_idx, x_len, x_overlap = self.split_tiles(width)

        canvas = None
        strip = None
        out_y = 0
        for i, (i_pos, i_len) in enumerate(zip(y_idx, y_len)):
            zi, zl = i_pos // self.vae_ratio, i_len // self.vae_ratio
            tiles = self._decode_tile_row(z[..., zi:zi + zl, :], x_idx, x_len)
            new_strip = None
            left_tail = None
            out_x = 0
            for j in range(len(x_idx)):
                tile = next(tiles)[:, :, frames]
                if i > 0:
                    tile = self.blend(strip[..., :, x_idx[j]:x_idx[j] + x_len[j]], tile, y_overlap[i - 1], dim=-2)
                if j > 0:
                    tile = self.blend(left_tail, tile, x_overlap[j - 1], dim=-1)
                left_tail = tile[..., :, -x_overlap[j]:].clone() if j < len(x_idx) - 1 else None
                if j < len(x_idx) - 1:
                    tile = tile[..., :, :-x_overlap[j]]
                if canvas is None:
                    canvas = torch.empty(*tile.shape[:-2], height, width, dtype=tile.dtype, device=tile.device)
                if i < len(y_idx) - 1:
                    if new_strip is None:
                        new_strip = torch.empty(*tile.shape[:-2], y_overlap[i], width, dtype=tile.dtype, device=tile.device)
                    new_strip[..., :, out_x:out_x + tile.shape[-1]] = tile[..., -y_overlap[i]:, :]
                    tile = tile[..., :-y_overlap[i], :]
                canvas[..., out_y:out_y + tile.shape[-2], out_x:out_x + tile.shape[-1]].copy_(tile)
                tile_height = tile.shape[-2]
                out_x += tile.shape[-1]
                del tile
            strip = new_strip
            out_y += tile_height
        return canvas

    def _adaptive_decode(self, z, frames=slice(None)):
        if self.tiling:
            return self.tiled_decode(z, frames)
        return self._decode_pixels(z)[:, :, frames]

    def _decode_temporal_chunks(self, z_len):
        pseudo_total_tokens = z_len + self.token_drop
        pad_tokens = (-pseudo_total_tokens) % self.tokens_chunk_size
        pseudo_total_tokens += pad_tokens
        num_chunks = pseudo_total_tokens // self.tokens_chunk_size - int(self.token_drop > 0)
        if num_chunks < 1:
            pad_tokens += self.tokens_chunk_size
            num_chunks += 1
        return pad_tokens, num_chunks

    def decode_temporal(self, z):
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t  # 20
        split_count = int(self.token_drop > 0) + 1  # 2

        pad_tokens, num_chunks = self._decode_temporal_chunks(z.shape[2])
        if pad_tokens > 0:
            pad_z = z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)
            z = torch.cat([z, pad_z], dim=2)

        parts = []
        dec_overlap = None

        for i in range(num_chunks):
            t_start_idx = i * self.tokens_chunk_size
            t_end_idx = t_start_idx + self.tokens_chunk_size + self.token_overlap
            clip_z = z[:, :, t_start_idx:t_end_idx, :, :]
            clip_dec = self._adaptive_decode(clip_z)

            for j in range(split_count):
                f_start_idx = j * chunk_dec
                f_end_idx = min(f_start_idx + chunk_dec, clip_dec.shape[2])
                clip_dec_chunk = clip_dec[:, :, f_start_idx:f_end_idx, :, :]
                clip_dec_chunk = clip_dec_chunk[:, :, self.frame_pre_padding:, :, :]

                if j == 0:
                    if dec_overlap is not None:
                        clip_dec_chunk = self.blend(dec_overlap, clip_dec_chunk, self.frame_overlap, dim=-3)
                        dec_overlap = None
                    parts.append(self._finalize_pixels(clip_dec_chunk))
                else:
                    dec_overlap = clip_dec_chunk

        if dec_overlap is not None:
            parts.append(self._finalize_pixels(dec_overlap))

        return torch.cat(parts, dim=2)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        mean = self.latents_mean.view(1, -1, 1, 1, 1).to(z)
        std = self.latents_std.view(1, -1, 1, 1, 1).to(z)
        z = z * std + mean
        return self.decode_temporal(z)
