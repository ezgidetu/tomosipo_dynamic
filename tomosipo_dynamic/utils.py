import torch
import numpy 

def to_numpy(x):
    """
    Convert a torch.Tensor to a numpy.ndarray, detaching and moving to CPU if necessary.
    """
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x

def to_torch(x, device="cuda", dtype=torch.float32):
    """
    Convert a numpy array (or torch.Tensor) to a torch.Tensor on the given device.
    """
    if isinstance(x, numpy.ndarray):
        x = torch.from_numpy(x)
    return x.to(dtype=dtype, device=device)


def move_time_to_first(x):
    """
    Move time dimension from last to first: (C, H, W, K) -> (K, C, H, W).
    """
    ndim = x.ndim

    if ndim == 4:
        axes = (-1, 0, 1, 2)
    elif ndim == 3:
        axes = (-1, 0, 1)
    else:
        raise ValueError(f"Unsupported input ndim={ndim}, expected 3 or 4.")

    if isinstance(x, torch.Tensor):
        return x.permute(*axes).contiguous()
    elif isinstance(x, numpy.ndarray):
        return numpy.ascontiguousarray(x.transpose(axes))
    else:
        raise TypeError(f"Unsupported type {type(x)} for move_time_to_first")

def move_time_to_last(x):
    """
    Move time dimension from first to last: (K, C, H, W) -> (C, H, W, K).
    """
    ndim = x.ndim

    if ndim == 4:
        axes = (1, 2, 3, 0)
    elif ndim == 3:
        axes = (1, 2, 0)
    else:
        raise ValueError(f"Unsupported input ndim={ndim}, expected 3 or 4.")

    if isinstance(x, torch.Tensor):
        return x.permute(*axes).contiguous()
    elif isinstance(x, numpy.ndarray):
        return numpy.ascontiguousarray(x.transpose(axes))
    else:
        raise TypeError(f"Unsupported type {type(x)} for move_time_to_last")
