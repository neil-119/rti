import torch
import torch.nn as nn

def rms_norm(x, weight=None, eps=1e-5):
    variance = x.pow(2).mean(-1, keepdim=True)
    normed = x * torch.rsqrt(variance + eps)
    if weight is not None:
        normed = normed * weight
    return normed

class RMSNorm(nn.Module):
    def __init__(self, dim, elementwise_affine=True, eps=1e-5):
        super().__init__()
        self.eps = eps
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x):
        return rms_norm(x, self.weight, self.eps)
