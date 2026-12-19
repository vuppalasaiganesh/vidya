"""PyTorch Metal and CUDA backends for Vidya group-64 exports."""
import torch
from torch.nn import functional as F


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the PyTorch build and NVIDIA driver.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Metal unavailable. Check MPS support or select cpu.")
    if name not in ("cpu", "mps", "cuda"):
        raise ValueError("Unknown device")
    return torch.device(name)


class AcceleratorMatrix:
    """Packed storage with tiled FP16 execution or pre-expanded FP16 storage."""
    def __init__(self, matrix, device, dense=False):
        self.n, self.k, self.bits = matrix.n, matrix.k, matrix.bits
        self.codes = matrix.codes.view(self.n, -1).to(device)
        self.scales = matrix.scales.view(self.n, -1).to(device)
        self.tile = max(1, 4_194_304 // self.k)
        self.weight = None
        if dense:
            self.weight = torch.empty(self.n, self.k, device=device, dtype=torch.float16)
            for i in range(0, self.n, self.tile):
                self.weight[i:i+self.tile] = self.decode(slice(i, i+self.tile))
            del self.codes, self.scales

    def decode(self, rows):
        raw = self.codes[rows]
        if self.bits == 4:
            values = (torch.stack((raw & 15, raw >> 4), -1).to(torch.int8) - 8).float()
        else:
            values = raw.float()
        weights = values.reshape(-1, self.k//64, 64) * self.scales[rows].unsqueeze(-1)
        return weights.reshape(-1, self.k).half()

    def embed(self, ids):
        return self.weight[ids] if self.weight is not None else self.decode(ids)

    def __call__(self, x):
        if self.weight is not None:
            return F.linear(x, self.weight)
        return torch.cat([F.linear(x, self.decode(slice(i, i+self.tile)))
                          for i in range(0, self.n, self.tile)], dim=-1)
