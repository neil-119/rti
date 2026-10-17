import torch
import torch.nn.functional as F

def pad_to_patch_size(video_x, patch_size):
    # video_x: [B, C, T, H, W]
    pt, ph, pw = patch_size
    pad_h = (ph - video_x.shape[3] % ph) % ph
    pad_w = (pw - video_x.shape[4] % pw) % pw
    pad_t = (pt - video_x.shape[2] % pt) % pt
    if pad_h > 0 or pad_w > 0 or pad_t > 0:
        video_x = F.pad(video_x, (0, pad_w, 0, pad_h, 0, pad_t), mode="replicate")
    return video_x
