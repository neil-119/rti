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
import time
import torch
import torch.nn as nn
from PIL import Image
import numpy as np
from safetensors import safe_open
import comfy_ldm_minimax_vae

device = "cuda" if torch.cuda.is_available() else "cpu"
vae_path = r"c:\repos\rti\models\minimax-h3\minimax_h3_video_vae_int8_convrot.safetensors"

print("Instantiating MiniMaxH3VideoVAE with encoder=True, decoder=True...")
vae = comfy_ldm_minimax_vae.MiniMaxH3VideoVAE(
    encoder=True, decoder=True, tiling=False
).to(device=device, dtype=torch.bfloat16)

state_dict = {}
with safe_open(vae_path, framework="pt", device="cpu") as f:
    keys = list(f.keys())
    print(f"Loading {len(keys)} tensors from safetensors...")
    for k in keys:
        if k.endswith(".weight") and f"{k}_scale" in keys:
            w = f.get_tensor(k).to(device)
            scale = f.get_tensor(f"{k}_scale").to(device)
            # dequantize int8 convrot weight
            deq = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(w, scale, 256, 2)
            state_dict[k] = deq.to(dtype=torch.bfloat16)
        elif k.endswith(".weight_scale") or k.endswith(".comfy_quant"):
            continue
        else:
            state_dict[k] = f.get_tensor(k).to(device=device, dtype=torch.bfloat16)

# Load state dict
missing, unexpected = vae.load_state_dict(state_dict, strict=False)
print(f"Loaded! Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
if len(missing) > 0:
    print("Sample missing:", missing[:10])

# Prepare test image (704x480)
img_path = r"c:\repos\rti\sample_output\sample_frame.jpg"
if not torch.os.path.exists(img_path):
    # Create gradient image
    arr = np.zeros((480, 704, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(0, 255, 704)[None, :]
    arr[:, :, 1] = np.linspace(0, 255, 480)[:, None]
    arr[:, :, 2] = 128
    img = Image.fromarray(arr)
else:
    img = Image.open(img_path).convert("RGB").resize((704, 480))

img_np = np.array(img).astype(np.float32) / 255.0
# [B=1, C=3, T=17, H=480, W=704] in range [-1, 1] for VAE encode
# MiniMax H3 VAE expects input in [-1, 1] per doc: (pixel * 2 - 1)
x = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).repeat(1, 1, 17, 1, 1).to(device=device, dtype=torch.bfloat16)
x = x * 2.0 - 1.0

print(f"Input video shape: {x.shape}, range: [{x.min().item():.2f}, {x.max().item():.2f}]")

with torch.no_grad():
    print("Encoding video to latents...")
    latents = vae.encode(x)
    print(f"Latents shape: {latents.shape}, mean: {latents.mean().item():.3f}, std: {latents.std().item():.3f}")

    print("Decoding latents back to video...")
    rec = vae.decode(latents.to(dtype=torch.bfloat16))
    print(f"Decoded shape: {rec.shape}, min: {rec.min().item():.3f}, max: {rec.max().item():.3f}")

# Save reconstructed frame 0, mid, last
for f_idx, name in [(0, "rec_frame0.png"), (8, "rec_frame8.png"), (-1, "rec_framelast.png")]:
    frame = rec[0, :, f_idx].permute(1, 2, 0).float().clamp(0, 1).cpu().numpy()
    out_img = Image.fromarray((frame * 255).astype(np.uint8))
    out_img.save(f"sample_output/{name}")
    print(f"Saved sample_output/{name}")
