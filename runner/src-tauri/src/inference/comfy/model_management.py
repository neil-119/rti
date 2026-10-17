import torch

def cast_to(tensor, device=None, dtype=None, copy=False):
    if tensor is None:
        return None
    return tensor.to(device=device, dtype=dtype, copy=copy)

def get_free_memory(device=None):
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info(device)
        return free
    return 10 * (1024 ** 3)

def intermediate_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

in_training = False
