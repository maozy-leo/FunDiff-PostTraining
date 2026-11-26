"""Burgers trajectories, train/test splitting, and regular-grid observations."""

from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from torch import Tensor
from torch.nn import functional as F

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "burger_data.mat"


def load_fields(path: Path, split: int, train: bool) -> Tensor:
    """Read scalar trajectories as contiguous float32 [B,1,T,X].

    Args:
        path: MAT file containing output [samples,time+1,space].
        split: Number of leading samples used for training.
        train: Select training samples when true, held-out samples otherwise.

    Returns:
        Fields with the final time slice removed, as in the published loader.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Burgers MAT file does not exist: {path}")
    arrays = loadmat(path, variable_names=["output"])
    if "output" not in arrays:
        raise ValueError(f"Expected MAT variable 'output' in {path}.")
    values = arrays["output"]
    if values.ndim != 3 or min(values.shape[1:]) < 2 or not 0 < split < len(values):
        raise ValueError(
            f"Expected [N,T+1,X] with 0 < split < N, got {values.shape}, split={split}."
        )
    selection = slice(0, split) if train else slice(split, None)
    return torch.from_numpy(
        np.ascontiguousarray(values[selection, None, :-1, :], dtype=np.float32)
    )


def resize(field: Tensor, shape: tuple[int, int]) -> Tensor:
    """Bilinearly resize [B,C,T,X] with the antialias convention used by JAX."""
    return F.interpolate(
        field,
        shape,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )


def observe(field: Tensor, factor: int, noise_level: float = 0) -> Tensor:
    """Return [B,1,ceil(T/d),ceil(X/d)] observations with noise std 0.2*level."""
    if factor < 1 or noise_level < 0:
        raise ValueError(
            f"Expected positive factor and nonnegative noise, got {factor}, {noise_level}."
        )
    coarse = field[:, :, ::factor, ::factor]
    return coarse + 0.2 * noise_level * torch.randn_like(coarse) if noise_level else coarse
