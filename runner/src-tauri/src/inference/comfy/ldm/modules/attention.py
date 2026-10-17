import torch
import torch.nn.functional as F

COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE = False

class ComfyAttention:
    pass

class AttentionTensorContainer:
    def __init__(self, tensor):
        self.tensor = tensor

def optimized_attention(q, k, v, heads, preferred_attention=None, mask=None, skip_reshape=False, transformer_options=None):
    if isinstance(q, AttentionTensorContainer):
        q = q.tensor
    if isinstance(k, AttentionTensorContainer):
        k = k.tensor
    if isinstance(v, AttentionTensorContainer):
        v = v.tensor

    # q, k, v are [B, heads, S, dim_head]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    # Reshape to [B, S, heads * dim_head]
    out = out.transpose(1, 2).contiguous().reshape(out.shape[0], out.shape[2], -1)
    return out
