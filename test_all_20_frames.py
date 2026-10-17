import sys
sys.path[:0] = [
    r'C:\Users\neilr\AppData\Local\uv\cache\archive-v0\W9zpdlFwkhwenLoO',
    r'C:\Users\neilr\AppData\Local\uv\cache\archive-v0\mcncyYcFwQvhaMsXHQvzJ',
    r'C:\Users\neilr\AppData\Local\uv\cache\archive-v0\yBtMno6ZRE3GCbnNmNu_x',
    r'C:\Users\neilr\AppData\Local\uv\cache\archive-v0\4_OXBw0Easf2Fui-LkbMF',
    r'c:\repos\rti\runner\src-tauri\src\inference',
    r'c:\repos\rti',
]
import os
import torch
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

# Load test image
img = Image.open(r"c:\repos\rti\sample_output\sample_frame.jpg").convert("RGB").resize((704, 480))
img_np = np.array(img).astype(np.float32) / 255.0
x = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).repeat(1, 1, 17, 1, 1).to(device=device, dtype=torch.bfloat16)
x = x * 2.0 - 1.0

with torch.no_grad():
    latents = vae.encode(x).to(dtype=torch.bfloat16)
    # Take first latent frame and repeat 5 times
    z1 = latents[:, :, :1].repeat(1, 1, 5, 1, 1)
    # Denormalize latents
    z1_denorm = z1 * vae.latents_std.view(1, -1, 1, 1, 1).to(z1) + vae.latents_mean.view(1, -1, 1, 1, 1).to(z1)
    # Decode 20 frames
    dec_20 = vae._decode_pixels(z1_denorm)
    dec_20 = vae._finalize_pixels(dec_20)

os.makedirs("sample_output/inspect_20", exist_ok=True)
for i in range(dec_20.shape[2]):
    f = (dec_20[0, :, i].permute(1, 2, 0).float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(f).save(f"sample_output/inspect_20/frame_{i:02d}.png")

print(f"Saved all 20 frames to sample_output/inspect_20/!")
