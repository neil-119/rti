import torch
import torch.nn as nn
import torch.nn.functional as F
from comfy.rmsnorm import RMSNorm, rms_norm

class DisableWeightInit:
    Linear = nn.Linear
    Conv3d = nn.Conv3d
    GroupNorm = nn.GroupNorm
    LayerNorm = nn.LayerNorm
    RMSNorm = RMSNorm

disable_weight_init = DisableWeightInit()

def cast_bias_weight(module, x, offloadable=True):
    return module.weight, module.bias, None

def uncast_bias_weight(module, weight, bias, stream=None):
    pass

def _fp16_linear_wanted(x):
    return False

def cast_to_input(scale, x):
    if scale is None:
        return None
    return scale.to(device=x.device, dtype=x.dtype)

class QuantizedTensor:
    pass

class CastBiasWeightContext:
    def __init__(self, module, x, offloadable=True):
        self.module = module

    def __enter__(self):
        return self.module.weight, self.module.bias

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

def linear_input_act(layer, x, act, act_weight=None, residual=None, residual_scale=None):
    if act == "rms_norm":
        if act_weight is not None:
            if hasattr(act_weight, "weight"):
                x = rms_norm(x, act_weight.weight, getattr(act_weight, "eps", 1e-5))
            else:
                x = rms_norm(x, act_weight, 1e-5)
        out = layer(x)
    elif act == "swiglu":
        gate, val = x.chunk(2, dim=-1)
        act_val = F.silu(gate) * val
        out = layer(act_val)
    elif act is None:
        out = layer(x)
    else:
        raise ValueError(f"Unknown activation: {act}")

    if residual is not None:
        if residual_scale is not None:
            out = residual + out * residual_scale
        else:
            out = residual + out
    return out
