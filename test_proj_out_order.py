import sys
sys.path[:0] = [
    r'C:\Users\neilr\AppData\Local\uv\cache\archive-v0\W9zpdlFwkhwenLoO',
    r'C:\Users\neilr\AppData\Local\uv\cache\archive-v0\mcncyYcFwQvhaMsXHQvzJ',
    r'C:\Users\neilr\AppData\Local\uv\cache\archive-v0\yBtMno6ZRE3GCbnNmNu_x',
    r'C:\Users\neilr\AppData\Local\uv\cache\archive-v0\4_OXBw0Easf2Fui-LkbMF',
    r'c:\repos\rti\runner\src-tauri\src\inference',
    r'c:\repos\rti',
]
import math
import torch
import torch.nn as nn
from PIL import Image
import numpy as np
from safetensors import safe_open
import comfy_ldm_minimax_vae

device = "cuda" if torch.cuda.is_available() else "cpu"
vae_path = r"c:\repos\rti\models\minimax-h3\minimax_h3_video_vae_int8_convrot.safetensors"

vae = comfy_ldm_minimax_vae.MiniMaxH3VideoVAE(
    encoder=True, decoder=True, tiling=False
).to(device=device, dtype=torch.bfloat16)

state_dict = {}
with safe_open(vae_path, framework="pt", device="cpu") as f:
    keys = list(f.keys())
    for k in keys:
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

img = Image.open(r"c:\repos\rti\sample_output\sample_frame.jpg").convert("RGB").resize((704, 480))
img_np = np.array(img).astype(np.float32) / 255.0
x = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).repeat(1, 1, 17, 1, 1).to(device=device, dtype=torch.bfloat16)
x = x * 2.0 - 1.0

with torch.no_grad():
    latents = vae.encode(x).to(dtype=torch.bfloat16)
    # Get raw output of ViT before unflattening:
    z = vae.post_quant_conv(latents * vae.latents_std.view(1, -1, 1, 1, 1).to(latents) + vae.latents_mean.view(1, -1, 1, 1, 1).to(latents))
    B, C, latent_T, latent_H, latent_W = z.shape
    h = vae.decoder.x_embedder(z.flatten(2).transpose(1, 2))
    num_patches = h.shape[1]
    num_suffix = 1 + vae.decoder.num_register_tokens
    h = torch.cat([h, vae.decoder.register_tokens.expand(B, -1, -1), torch.zeros_like(h[:, 0:1, :])], dim=1)
    img_ids = comfy_ldm_minimax_vae.create_token_ids((latent_T, latent_H, latent_W), z.device, z.dtype).expand(B, -1, -1)
    suffix_ids = torch.zeros((B, num_suffix, 3), device=z.device, dtype=img_ids.dtype)
    img_ids = torch.cat([img_ids, suffix_ids], dim=1)
    rotary_pos_emb = vae.decoder.pos_embed(img_ids)
    for block in vae.decoder.transformer_blocks:
        h = block(h, rotary_pos_emb)
    raw_out = vae.decoder.proj_out(vae.decoder.norm_out(h))[:, :num_patches, :]

# Test Order A: [c=3, t=4, h=16, w=16]
outA = raw_out.view(B, latent_T, latent_H, latent_W, 3, 4, 16, 16).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(B, 3, latent_T * 4, latent_H * 16, latent_W * 16)
recA = vae._finalize_pixels(outA)
fA = (recA[0, :, 0].permute(1, 2, 0).float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
Image.fromarray(fA).save("sample_output/order_A_c_t_h_w.png")

# Test Order B: [t=4, c=3, h=16, w=16]
outB = raw_out.view(B, latent_T, latent_H, latent_W, 4, 3, 16, 16).permute(0, 5, 1, 4, 2, 6, 3, 7).reshape(B, 3, latent_T * 4, latent_H * 16, latent_W * 16)
recB = vae._finalize_pixels(outB)
fB = (recB[0, :, 0].permute(1, 2, 0).float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
Image.fromarray(fB).save("sample_output/order_B_t_c_h_w.png")

# Test Order C: [t=4, h=16, w=16, c=3]
outC = raw_out.view(B, latent_T, latent_H, latent_W, 4, 16, 16, 3).permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(B, 3, latent_T * 4, latent_H * 16, latent_W * 16)
recC = vae._finalize_pixels(outC)
fC = (recC[0, :, 0].permute(1, 2, 0).float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
Image.fromarray(fC).save("sample_output/order_C_t_h_w_c.png")

print("Saved Order A, B, C images!")
