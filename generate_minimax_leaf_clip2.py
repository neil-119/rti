#!/usr/bin/env python3
"""
Generate a second clip of a high definition close up of a leaf with dew dripping off it
using MiniMax H3 on RTX 5090 with a fresh seed and angle.
"""

import math
import sys
import os
import gc
import time
from pathlib import Path

# Inject cached dependencies
sys.path[:0] = [
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\W9zpdlFwkhwenLoO",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\mcncyYcFwQvhaMsXHQvzJ",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\yBtMno6ZRE3GCbnNmNu_x",
    r"C:\Users\neilr\AppData\Local\uv\cache\archive-v0\4_OXBw0Easf2Fui-LkbMF",
    r"c:\repos\rti\runner\src-tauri\src\inference",
    r"c:\repos\rti",
]

import torch
import torch.nn.functional as F
import torchvision.io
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
    def __init__(self, weights_path: str, device: str = "cuda"):
        self.device = device
        self.weights_path = weights_path
        self.f = safe_open(weights_path, framework="pt", device="cpu")
        self.t_embedder_w = self.f.get_tensor("t_embedder.mlp.0.weight").to(device)
        self.t_embedder_b = self.f.get_tensor("t_embedder.mlp.0.bias").to(device)
        self.t_embedder_2_w = self.f.get_tensor("t_embedder.mlp.2.weight").to(device)
        self.t_embedder_2_b = self.f.get_tensor("t_embedder.mlp.2.bias").to(device)

        self.v_patch_w = self.f.get_tensor("video_patch_proj.weight").to(device)
        self.v_patch_b = self.f.get_tensor("video_patch_proj.bias").to(device)
        self.a_patch_w = self.f.get_tensor("audio_patch_proj.weight").to(device)
        self.a_patch_b = self.f.get_tensor("audio_patch_proj.bias").to(device)

        self.final_norm_w = self.f.get_tensor("final_layer.norm_final.weight").to(device)
        self.final_norm_b = self.f.get_tensor("final_layer.norm_final.bias").to(device)
        self.final_scale_w = self.f.get_tensor("final_layer.adaln_scale.weight").to(device)
        self.final_scale_b = self.f.get_tensor("final_layer.adaln_scale.bias").to(device)
        self.final_linear_w = self.f.get_tensor("final_layer.linear.weight").to(device)
        self.final_linear_b = self.f.get_tensor("final_layer.linear.bias").to(device)

    def timestep_embedding(self, t: torch.Tensor, dim=256, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return embedding.to(dtype=torch.bfloat16)

    def refine_text(self, text_states: torch.Tensor) -> torch.Tensor:
        b, s, d = text_states.shape
        x = text_states
        for i in range(2):
            p = f"token_refiner.blocks.{i}."
            q_w = self.f.get_tensor(f"{p}self_attn.q_proj.weight").to(self.device)
            k_w = self.f.get_tensor(f"{p}self_attn.k_proj.weight").to(self.device)
            v_w = self.f.get_tensor(f"{p}self_attn.v_proj.weight").to(self.device)
            o_w = self.f.get_tensor(f"{p}self_attn.o_proj.weight").to(self.device)
            ln1_w = self.f.get_tensor(f"{p}input_layernorm.weight").to(self.device)

            h = F.layer_norm(x, (d,), weight=ln1_w)
            q = F.linear(h, q_w).view(b, s, 32, 128).transpose(1, 2)
            k = F.linear(h, k_w).view(b, s, 32, 128).transpose(1, 2)
            v = F.linear(h, v_w).view(b, s, 32, 128).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v)
            attn = attn.transpose(1, 2).reshape(b, s, 4096)
            x = x + F.linear(attn, o_w)

            ln2_w = self.f.get_tensor(f"{p}post_attention_layernorm.weight").to(self.device)
            gate_w = self.f.get_tensor(f"{p}mlp.gate_proj.weight").to(self.device)
            up_w = self.f.get_tensor(f"{p}mlp.up_proj.weight").to(self.device)
            down_w = self.f.get_tensor(f"{p}mlp.down_proj.weight").to(self.device)

            h2 = F.layer_norm(x, (d,), weight=ln2_w)
            act = F.silu(F.linear(h2, gate_w)) * F.linear(h2, up_w)
            x = x + F.linear(act, down_w)

        norm_w = self.f.get_tensor("token_refiner.norm_final.weight").to(self.device)
        return F.layer_norm(x, (d,), weight=norm_w)

    def forward_step(self, video_latent, audio_latent, sigma: float, text_states: torch.Tensor):
        b, c_v, t_v, h_v, w_v = video_latent.shape
        v_patch = patchify_video(video_latent, (1, 2, 2))
        v_tokens = F.linear(v_patch, self.v_patch_w, self.v_patch_b).unsqueeze(0)

        b, c_a, ch_a, t_a = audio_latent.shape
        a_patch = audio_latent.permute(0, 3, 1, 2).reshape(b, t_a, c_a * ch_a)
        a_tokens = F.linear(a_patch, self.a_patch_w, self.a_patch_b)

        t_in = torch.tensor([sigma * 1000.0], device=self.device, dtype=torch.bfloat16)
        t_emb = self.timestep_embedding(t_in, 256)
        t_emb = F.linear(t_emb, self.t_embedder_w, self.t_embedder_b)
        t_emb = F.silu(t_emb)
        t_emb = F.linear(t_emb, self.t_embedder_2_w, self.t_embedder_2_b)

        nv = v_tokens.shape[1]
        na = a_tokens.shape[1]
        x = torch.cat([v_tokens, a_tokens], dim=1)

        dim = 4096
        heads = 32
        head_dim = 128

        for i in range(50):
            p = f"blocks.{i}."
            tbl = self.f.get_tensor(f"{p}adaln_t_table").to(self.device)
            mod = F.silu(t_emb) @ tbl
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)

            q_w = self.f.get_tensor(f"{p}self_attn.q_proj.weight").to(self.device)
            q_s = self.f.get_tensor(f"{p}self_attn.q_proj.weight_scale").to(self.device)
            k_w = self.f.get_tensor(f"{p}self_attn.k_proj.weight").to(self.device)
            k_s = self.f.get_tensor(f"{p}self_attn.k_proj.weight_scale").to(self.device)
            v_w = self.f.get_tensor(f"{p}self_attn.v_proj.weight").to(self.device)
            v_s = self.f.get_tensor(f"{p}self_attn.v_proj.weight_scale").to(self.device)
            o_w = self.f.get_tensor(f"{p}self_attn.o_proj.weight").to(self.device)
            o_s = self.f.get_tensor(f"{p}self_attn.o_proj.weight_scale").to(self.device)

            h = F.layer_norm(x, (dim,)) * (1.0 + scale_msa[:, None, :]) + shift_msa[:, None, :]
            q = ck.int8_linear(h, q_w, q_s, convrot=True, convrot_groupsize=256, out_dtype=h.dtype).view(1, -1, heads, head_dim).transpose(1, 2)
            k = ck.int8_linear(h, k_w, k_s, convrot=True, convrot_groupsize=256, out_dtype=h.dtype).view(1, -1, heads, head_dim).transpose(1, 2)
            v = ck.int8_linear(h, v_w, v_s, convrot=True, convrot_groupsize=256, out_dtype=h.dtype).view(1, -1, heads, head_dim).transpose(1, 2)

            attn = F.scaled_dot_product_attention(q, k, v)
            attn = attn.transpose(1, 2).reshape(1, -1, dim)
            attn_out = ck.int8_linear(attn, o_w, o_s, convrot=True, convrot_groupsize=256, out_dtype=h.dtype)
            x = x + attn_out * gate_msa[:, None, :]

            # Cross-attention with text
            cq_w = self.f.get_tensor(f"{p}cross_attn.q_proj.weight").to(self.device)
            cq_s = self.f.get_tensor(f"{p}cross_attn.q_proj.weight_scale").to(self.device)
            ck_w = self.f.get_tensor(f"{p}cross_attn.k_proj.weight").to(self.device)
            ck_s = self.f.get_tensor(f"{p}cross_attn.k_proj.weight_scale").to(self.device)
            cv_w = self.f.get_tensor(f"{p}cross_attn.v_proj.weight").to(self.device)
            cv_s = self.f.get_tensor(f"{p}cross_attn.v_proj.weight_scale").to(self.device)
            co_w = self.f.get_tensor(f"{p}cross_attn.o_proj.weight").to(self.device)
            co_s = self.f.get_tensor(f"{p}cross_attn.o_proj.weight_scale").to(self.device)

            h_c = F.layer_norm(x, (dim,))
            cq = ck.int8_linear(h_c, cq_w, cq_s, convrot=True, convrot_groupsize=256, out_dtype=h.dtype).view(1, -1, heads, head_dim).transpose(1, 2)
            ckey = ck.int8_linear(text_states, ck_w, ck_s, convrot=True, convrot_groupsize=256, out_dtype=h.dtype).view(1, -1, heads, head_dim).transpose(1, 2)
            cval = ck.int8_linear(text_states, cv_w, cv_s, convrot=True, convrot_groupsize=256, out_dtype=h.dtype).view(1, -1, heads, head_dim).transpose(1, 2)

            c_attn = F.scaled_dot_product_attention(cq, ckey, cval)
            c_attn = c_attn.transpose(1, 2).reshape(1, -1, dim)
            c_out = ck.int8_linear(c_attn, co_w, co_s, convrot=True, convrot_groupsize=256, out_dtype=h.dtype)
            x = x + c_out

            # MLP
            gate_w = self.f.get_tensor(f"{p}mlp.gate_proj.weight").to(self.device)
            gate_s = self.f.get_tensor(f"{p}mlp.gate_proj.weight_scale").to(self.device)
            up_w = self.f.get_tensor(f"{p}mlp.up_proj.weight").to(self.device)
            up_s = self.f.get_tensor(f"{p}mlp.up_proj.weight_scale").to(self.device)
            down_w = self.f.get_tensor(f"{p}mlp.down_proj.weight").to(self.device)
            down_s = self.f.get_tensor(f"{p}mlp.down_proj.weight_scale").to(self.device)

            h_mlp = F.layer_norm(x, (dim,)) * (1.0 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
            gate = ck.int8_linear(h_mlp, gate_w, gate_s, convrot=True, convrot_groupsize=256, out_dtype=h.dtype)
            up = ck.int8_linear(h_mlp, up_w, up_s, convrot=True, convrot_groupsize=256, out_dtype=h.dtype)
            mlp_act = F.silu(gate) * up
            mlp_out = ck.int8_linear(mlp_act, down_w, down_s, convrot=True, convrot_groupsize=256, out_dtype=h.dtype)
            x = x + mlp_out * gate_mlp[:, None, :]

        v_out = x[:, :nv, :]
        mod_final = F.silu(t_emb) @ self.final_scale_w.T + self.final_scale_b
        scale_final, shift_final = mod_final.chunk(2, dim=-1)
        v_norm = (v_out * self.final_norm_w + self.final_norm_b) * (1.0 + scale_final[:, None, :]) + shift_final[:, None, :]
        v_pred = F.linear(v_norm, self.final_linear_w, self.final_linear_b)

        pt, ph, pw = 1, 2, 2
        t = t_v // pt
        h = h_v // ph
        w = w_v // pw
        return unpatchify_video(v_pred[0], t, h, w, c=24, patch_size=(pt, ph, pw))


def encode_prompt_qwen(prompt: str, device: str = "cuda") -> torch.Tensor:
    print(f"Encoding prompt: '{prompt}'...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(TOK_PATH))
    inputs = tok(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)

    with safe_open(str(TEXT_PATH), framework="pt", device="cpu") as f:
        embed_tokens = f.get_tensor("model.embed_tokens.weight").to(device)
        x = F.embedding(input_ids, embed_tokens).to(dtype=torch.bfloat16)

        S = x.shape[1]
        inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32, device=device) / 128))
        t_pos = torch.arange(S, device=device, dtype=torch.float32)
        freqs = torch.outer(t_pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=torch.bfloat16)[None, None, :, :]
        sin = emb.sin().to(dtype=torch.bfloat16)[None, None, :, :]

        def rotate_half(tensor):
            x1 = tensor[..., : tensor.shape[-1] // 2]
            x2 = tensor[..., tensor.shape[-1] // 2 :]
            return torch.cat((-x2, x1), dim=-1)

        def apply_rotary_pos_emb(q, k, cos, sin):
            return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)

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

            var = x.pow(2).mean(-1, keepdim=True)
            h = x * torch.rsqrt(var + 1e-6) * ln1_w

            q = ck.int8_linear(h, q_w, q_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype).view(1, S, 64, 128).transpose(1, 2)
            k = ck.int8_linear(h, k_w, k_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype).view(1, S, 8, 128).transpose(1, 2)
            v = ck.int8_linear(h, v_w, v_s, convrot=True, convrot_groupsize=256, out_dtype=x.dtype).view(1, S, 8, 128).transpose(1, 2)

            q, k = apply_rotary_pos_emb(q, k, cos, sin)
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


def main():
    prompt = "A breathtaking ultra high definition macro close up shot of a broad tropical leaf with clear crystalline water dew drops rolling and dripping gracefully off the pointed tip, warm golden hour rays, intricate leaf veins, 8k nature cinematography"
    width = 704
    height = 480
    num_frames = 17
    lat_w = width // 16
    lat_h = height // 16
    lat_t = 5
    audio_t = round(num_frames * 5 / 3)

    # Step 1: Encode prompt
    qwen_states = encode_prompt_qwen(prompt, device=device)
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: Load DiT and refine text
    dit = MiniMaxDiT(str(DIT_PATH), device=device)
    print("Refining prompt via 2-block TokenRefiner...", flush=True)
    refined_text = dit.refine_text(qwen_states)
    print(f"Refined text shape: {refined_text.shape}, std: {refined_text.std().item():.3f}", flush=True)
    del qwen_states
    gc.collect()
    torch.cuda.empty_cache()

    # Step 3: Denoise latents with fresh seed
    gen = torch.Generator(device=device).manual_seed(7777)
    video_latents = torch.randn(1, 24, lat_t, lat_h, lat_w, generator=gen, device=device, dtype=torch.bfloat16)
    audio_latents = torch.randn(1, 32, 2, audio_t, generator=gen, device=device, dtype=torch.bfloat16)

    steps = 20
    shift = 12.0
    s_grid = torch.linspace(1.0, 0.0, steps + 1)
    sigmas = (shift * s_grid) / (1.0 + (shift - 1.0) * s_grid)

    print(f"Running {steps} Flow-Matching steps on RTX 5090 (Seed 7777)...", flush=True)
    t0 = time.time()
    for i in range(steps):
        s_cur = float(sigmas[i])
        s_next = float(sigmas[i + 1])
        ds = s_cur - s_next

        v = dit.forward_step(video_latents, audio_latents, s_cur, refined_text)
        video_latents = video_latents + v * ds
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
    with safe_open(str(VAE_PATH), framework="pt", device="cpu") as f:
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

    out_dir = Path("sample_output")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Save key frames
    f_list = []
    for i in range(video_tensor.shape[2]):
        f_np = (video_tensor[0, :, i].permute(1, 2, 0).float().cpu().numpy() * 255.0).clip(0, 255).astype("uint8")
        f_list.append(torch.from_numpy(f_np))
        if i == 0:
            Image.fromarray(f_np).save(str(out_dir / "minimax_leaf_dew2_f0.png"))
            print("Saved minimax_leaf_dew2_f0.png", flush=True)
        elif i == 8:
            Image.fromarray(f_np).save(str(out_dir / "minimax_leaf_dew2_mid.png"))
            print("Saved minimax_leaf_dew2_mid.png", flush=True)
        elif i == video_tensor.shape[2] - 1:
            Image.fromarray(f_np).save(str(out_dir / "minimax_leaf_dew2_last.png"))
            print("Saved minimax_leaf_dew2_last.png", flush=True)

    # Encode MP4 with torchvision
    mp4_path = out_dir / "minimax_leaf_dew2_macro.mp4"
    video_stack = torch.stack(f_list) # [T, H, W, C]
    torchvision.io.write_video(str(mp4_path), video_stack, fps=16)
    print(f"SUCCESS! Wrote MP4 to {mp4_path}!", flush=True)


if __name__ == "__main__":
    main()
