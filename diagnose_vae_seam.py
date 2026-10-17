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
from PIL import Image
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

# Check proj_out weight and bias
proj_w = vae.decoder.proj_out.weight.data # [3072, 2048]
proj_b = vae.decoder.proj_out.bias.data if vae.decoder.proj_out.bias is not None else None
print("proj_out weight shape:", proj_w.shape)
if proj_b is not None:
    print("proj_out bias shape:", proj_b.shape)
    # Reshape bias to [3, 4, 16, 16]
    b_patch = proj_b.view(3, 4, 16, 16)
    print("Bias spatial std per channel:", b_patch.std(dim=(-2, -1)).tolist())
    print("Bias mean per channel:", b_patch.mean(dim=(-2, -1)).tolist())
    # Is the bias itself non-uniform across the 16x16 patch?
    print("Bias center [8, 8]:", b_patch[:, 0, 8, 8].tolist())
    print("Bias corner [0, 0]:", b_patch[:, 0, 0, 0].tolist())
    print("Bias corner [15, 15]:", b_patch[:, 0, 15, 15].tolist())

# Check norm_out
print("norm_out weight shape:", vae.decoder.norm_out.weight.shape)
print("norm_out bias shape:", vae.decoder.norm_out.bias.shape if vae.decoder.norm_out.bias is not None else "None")

# What about x_embedder?
print("x_embedder weight shape:", vae.decoder.x_embedder.weight.shape)
print("x_embedder bias shape:", vae.decoder.x_embedder.bias.shape if vae.decoder.x_embedder.bias is not None else "None")
