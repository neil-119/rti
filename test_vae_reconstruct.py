#!/usr/bin/env python3
import math
import sys
from pathlib import Path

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
from safetensors import safe_open
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
VAE_PATH = r"c:\repos\rti\models\minimax-h3\minimax_h3_video_vae_int8_convrot.safetensors"

# Test image
img_path = r"c:\repos\rti\sample_output\sample_frame.jpg"
img = Image.open(img_path).convert("RGB").resize((704, 480))
img_t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0 if 'np' in dir() else None
