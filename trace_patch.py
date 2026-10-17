import sys
sys.path[:0] = [
    r'C:\Users\neilr\AppData\Local\uv\cache\archive-v0\W9zpdlFwkhwenLoO',
    r'C:\Users\neilr\AppData\Local\uv\cache\archive-v0\mcncyYcFwQvhaMsXHQvzJ',
    r'C:\Users\neilr\AppData\Local\uv\cache\archive-v0\yBtMno6ZRE3GCbnNmNu_x',
    r'C:\Users\neilr\AppData\Local\uv\cache\archive-v0\4_OXBw0Easf2Fui-LkbMF',
    r'c:\repos\rti\runner\src-tauri\src\inference',
    r'c:\repos\rti',
]
import torch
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

def inspect_patch(out_tensor, label):
    # out_tensor: [1, 3072]
    p = out_tensor.view(1, 3, 4, 16, 16)
    p = vae._finalize_pixels(p) # [1, 3, 4, 16, 16]
    r = p[0, 0, 0].cpu().float().numpy() * 255.0 # [16, 16]
    print(f"=== {label} ===")
    print(f"Corner [0, 0]: {r[0, 0]:.1f}, Center [8, 8]: {r[8, 8]:.1f}, Bulge [12, 5]: {r[12, 5]:.1f}, min: {r.min():.1f}, max: {r.max():.1f}")

with torch.no_grad():
    # 1. Direct proj_out on zeros
    h_zero = torch.zeros(1, 2048, device=device, dtype=torch.bfloat16)
    out_zero = vae.decoder.proj_out(h_zero)
    inspect_patch(out_zero, "proj_out(0)")

    # 2. Direct proj_out on norm_out(x_embedder.bias)
    h_bias = vae.decoder.norm_out(vae.decoder.x_embedder.bias.unsqueeze(0))
    out_bias = vae.decoder.proj_out(h_bias)
    inspect_patch(out_bias, "proj_out(norm_out(x_embedder.bias))")

    # 3. Direct proj_out on norm_out(ones)
    h_ones = vae.decoder.norm_out(torch.ones(1, 2048, device=device, dtype=torch.bfloat16))
    out_ones = vae.decoder.proj_out(h_ones)
    inspect_patch(out_ones, "proj_out(norm_out(ones))")

    # 4. Check real token input:
    # A real latent image is not 0, what is its mean and std?
    # In LATENTS_MEAN: mean is ~0.1, std is ~1.5
    # When z = latents_mean (normalized latents = 0):
    z_norm0 = torch.zeros(1, 24, 1, 1, 1, device=device, dtype=torch.bfloat16)
    # decode: z_denorm = z_norm0 * std + mean = mean!
    z_denorm = vae.latents_mean.view(1, -1, 1, 1, 1).to(device=device, dtype=torch.bfloat16)
    z_pqc = vae.post_quant_conv(z_denorm)
    h_mean = vae.decoder.x_embedder(z_pqc.flatten(2).transpose(1, 2))
    out_mean = vae.decoder.proj_out(vae.decoder.norm_out(h_mean))
    inspect_patch(out_mean, "proj_out(norm_out(x_embedder(latents_mean)))")
