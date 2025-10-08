import torch
import numpy 

def reshape_if_flat(data, target_shape): # TODO: will go utils
    expected_size = numpy.prod(target_shape)
    actual_size = data.numel() if hasattr(data, "numel") else data.size

    if data.shape != target_shape:
        if actual_size == expected_size:
            return data.reshape(target_shape)
        else:
            raise ValueError(f"Cannot reshape input of shape {data.shape} (size {actual_size}) "
                             f"to expected shape {target_shape} (size {expected_size})")
    return data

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

# TODO: should go to Data module when implemented
def rebin_projections(y, bin_size):
    is_tensor = isinstance(y, torch.Tensor)

    if is_tensor:
        device = y.device
        dtype = y.dtype
        y_np = to_numpy(y)
    else:
        y_np = y

    if y_np.ndim != 4:
        raise ValueError(f"Expected shape (det_row, bin_size, det_col, num_bins), got {y_np.shape}")

    det_row, old_bin_size, det_col, old_num_bins = y_np.shape
    total_proj = old_bin_size * old_num_bins
    new_num_bins = total_proj // bin_size
    total_used = new_num_bins * bin_size

    y_flat = y_np.transpose(1, 3, 0, 2).reshape(-1, det_row, det_col) # (total_proj, det_row, det_col)

    y_binned = y_flat[:total_used].reshape(new_num_bins, bin_size, det_row, det_col)
    y_binned = y_binned.transpose(2, 1, 3, 0)  # Back to (det_row, bin_size, det_col, new_num_bins)

    if is_tensor:
        return torch.tensor(y_binned, device=device, dtype=dtype)
    else:
        return y_binned
    

def rebin_projections_temp(y, bin_size):
    if isinstance(y, torch.Tensor):
        y_np = y.squeeze(0).cpu()  # (projections, detector, bins)
        permuted = y_np.permute(2, 0, 1)  # (bins, projections, detector)
        flat_proj = permuted.reshape(-1, y_np.shape[1])  # (total_proj, detector)
        num_bins = flat_proj.shape[0] // bin_size
        binned_proj = flat_proj[:num_bins * bin_size].reshape(num_bins, bin_size, y_np.shape[1])
        binned = binned_proj.permute(1, 2, 0).unsqueeze(0)  # (1, bin_size, detectors, num_bins)
    else:
        y_np = y.squeeze(0)  # (sources, detectors, frames)
        flat_proj = y_np.transpose(2, 0, 1).reshape(-1, y_np.shape[1])  # (total_proj, detectors)
        num_bins = flat_proj.shape[0] // bin_size
        binned_proj = flat_proj[:num_bins * bin_size].reshape(num_bins, bin_size, y_np.shape[1])
        binned = binned_proj.transpose(1, 2, 0)[numpy.newaxis, ...]  # (1, bin_size, detectors, num_bins)

    return binned

