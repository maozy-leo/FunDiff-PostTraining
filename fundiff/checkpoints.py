"""Portable PyTorch checkpoints, including model identity and FAE pairing."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn

from .models.factory import ModelSpec, build_model


def fingerprint(path: Path) -> str:
    """Return the SHA-256 identity of the exact FAE checkpoint used for DiT training."""
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_history(output: Path, resume: Path | None) -> Path:
    """Select the history directory and guard against mixing training runs.

    Args:
        output: Base checkpoint path supplied to the training command.
        resume: Checkpoint to resume from, if any.

    Returns:
        Directory for the numbered checkpoints.

    Raises:
        FileExistsError: If existing history requires resuming from its latest file.
    """
    directory = output.with_name(f"{output.name}.checkpoints")
    latest = max(directory.glob("step-*.pt"), default=None)
    if latest is not None and (resume is None or resume.resolve() != latest.resolve()):
        raise FileExistsError(
            f"Checkpoint history already exists at {directory}. "
            f"Resume from {latest} or use a new --output."
        )
    return directory


def save_atomic(payload: dict, path: Path, *, should_replace: bool = True) -> None:
    """Publish a complete checkpoint atomically.

    Args:
        payload: Model, optimizer, and run state to serialize.
        path: Path to publish once serialization is complete.
        should_replace: Whether to replace an existing checkpoint at path.

    Raises:
        FileExistsError: If path already exists and should_replace is false.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        if should_replace:
            os.replace(temporary, path)
        else:
            # Link on the same filesystem to publish without overwriting an archive.
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_checkpoint(path: Path) -> dict:
    """Load a native checkpoint on CPU and validate its schema version."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != 1:
        raise ValueError(f"Unsupported FunDiff checkpoint at {path}.")
    return payload


def restore_model(
    path: Path, device: torch.device, ema: bool = True
) -> tuple[nn.Module, dict]:
    """Restore the model and metadata, using DDPM EMA weights for inference."""
    payload = read_checkpoint(path)
    model = build_model(ModelSpec(**payload["spec"]))
    weights = payload.get("ema") if ema else None
    model.load_state_dict(weights if weights is not None else payload["model"])
    return model.to(device).eval(), payload


def load_fae(
    path: Path,
    spec: ModelSpec,
    device: torch.device,
    expected_hash: str | None = None,
) -> tuple[nn.Module, str]:
    """Load a frozen FAE matching a DiT's architecture, PDE variant and saved identity."""
    digest = fingerprint(path)
    if expected_hash is not None and digest != expected_hash:
        raise ValueError("The FAE checkpoint does not match this DiT checkpoint.")
    model, payload = restore_model(path, device)
    if ModelSpec(**payload["spec"]) != ModelSpec("fae", spec.profile, spec.use_pde):
        raise ValueError(f"Expected matching FAE for {spec}, got {payload['spec']}.")
    return model.requires_grad_(False), digest
