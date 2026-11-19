"""Shared image I/O: PNG / npy decoding and 8-bit quantization.

Both the offline evaluation and the online API must go through this module,
so that a given image produces exactly the same tensor in both places.

Tensor convention (same as the v3 interface table):
    float32, shape [N, 3, 32, 32], values in [0, 1].
"""
from __future__ import annotations

import io

import numpy as np
import torch
from PIL import Image

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NPY_MAGIC = b"\x93NUMPY"
IMAGE_SIZE = 32


def sniff_format(data: bytes) -> str:
    """Return 'png' or 'npy' based on the file's magic bytes.

    Anything else (JPEG in particular) is rejected: lossy formats would
    destroy the adversarial perturbation in transit.
    """
    if data.startswith(PNG_MAGIC):
        return "png"
    if data.startswith(NPY_MAGIC):
        return "npy"
    raise ValueError("unsupported format: only PNG or .npy uploads are accepted")


def quantize(x: torch.Tensor) -> torch.Tensor:
    """float [0,1] tensor -> uint8 tensor (round to nearest of 256 levels)."""
    return (x.clamp(0, 1) * 255.0).round().to(torch.uint8)


def dequantize(x_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 tensor -> float32 [0,1] tensor."""
    return x_uint8.to(torch.float32) / 255.0


def _check_hwc(arr: np.ndarray) -> np.ndarray:
    if arr.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(
            f"expected a {IMAGE_SIZE}x{IMAGE_SIZE} RGB image, got shape {arr.shape}"
        )
    return arr


def decode_png(data: bytes) -> torch.Tensor:
    """PNG bytes -> float32 [1, 3, 32, 32] in [0, 1]."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    arr = _check_hwc(np.asarray(img, dtype=np.uint8))
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0)
    return dequantize(x)


def decode_npy(data: bytes) -> torch.Tensor:
    """.npy bytes -> float32 [1, 3, 32, 32] in [0, 1].

    Accepts uint8 arrays shaped [32,32,3] (HWC) or [3,32,32] (CHW).
    Float arrays in [0,1] are also accepted and are quantized to 8 bits,
    so the API never sees more precision than a PNG could carry.
    """
    arr = np.load(io.BytesIO(data), allow_pickle=False)
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
        arr = np.round(arr * 255.0).astype(np.uint8)
    arr = _check_hwc(arr)
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0)
    return dequantize(x)


def decode(data: bytes) -> torch.Tensor:
    """Decode an uploaded file (PNG or npy) to a [1, 3, 32, 32] float tensor."""
    fmt = sniff_format(data)
    return decode_png(data) if fmt == "png" else decode_npy(data)


def encode_png(x: torch.Tensor) -> bytes:
    """float [3,32,32] or [1,3,32,32] tensor in [0,1] -> PNG bytes."""
    if x.dim() == 4:
        x = x[0]
    arr = quantize(x).permute(1, 2, 0).cpu().numpy()
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Added for Part B. The functions above are unchanged.
# ---------------------------------------------------------------------------

def requantize(x: torch.Tensor) -> torch.Tensor:
    """float [0,1] tensor -> float tensor on the 8-bit grid, i.e. exactly what the API would see."""
    return dequantize(quantize(x.detach()))


def encode_npy(x: torch.Tensor) -> bytes:
    """float [3,32,32] or [1,3,32,32] tensor in [0,1] -> .npy bytes (uint8, CHW); decode_npy reads it back."""
    if x.dim() == 4:
        x = x[0]
    buf = io.BytesIO()
    np.save(buf, quantize(x).cpu().numpy(), allow_pickle=False)
    return buf.getvalue()


def load_cifar10_subset(n: int, root: str = "data"):
    """First n images of the fixed CIFAR-10 test subset (common/attack_config.py).

    Returns x float32 [n,3,32,32] in [0,1], y int64 [n], idx int64 [n].
    """
    import torchvision

    from common.attack_config import fixed_subset_indices

    ds = torchvision.datasets.CIFAR10(root, train=False, download=True)
    idx = fixed_subset_indices(n)
    x = dequantize(torch.from_numpy(ds.data[idx.numpy()]).permute(0, 3, 1, 2))
    y = torch.tensor(ds.targets)[idx]
    return x, y, idx
