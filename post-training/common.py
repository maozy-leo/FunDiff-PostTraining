"""Paired FunDiff checkpoints and endpoint physics shared by post-training jobs."""

import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fundiff.checkpoints import load_fae, restore_model
from fundiff.models.coordinate import Autoencoder, DiT, FieldDecoder, TanhGELU
from fundiff.models.factory import ModelSpec
from fundiff.physics import coordinate_residual, derivatives


def load_pair(
    dit_path: Path,
    fae_path: Path,
    device: torch.device,
) -> tuple[DiT, Autoencoder, dict[str, Any]]:
    """Restore a DiT together with the exact frozen FAE used to train it.

    Args:
        dit_path: Native DiT checkpoint, including architecture and FAE digest.
        fae_path: Paired FAE checkpoint to verify and restore.
        device: Device for both models.

    Returns:
        DiT, frozen FAE and native DiT checkpoint metadata. Both models are
        in evaluation mode. The DiT remains trainable.
    """
    dit, payload = restore_model(dit_path, device)
    spec = ModelSpec(**payload["spec"])
    if spec.method != "dit" or not payload.get("fae_hash"):
        raise ValueError(f"Expected a DiT with a paired FAE hash at {dit_path}.")

    fae, _ = load_fae(
        fae_path,
        spec,
        device,
        payload["fae_hash"],
    )
    # The without-PDE FAE also needs stable mixed third derivatives in this
    # stage. The replacement uses the same tanh formula and has no parameters.
    for name, layer in list(fae.decoder.named_modules()):
        if isinstance(layer, nn.GELU) and layer.approximate == "tanh":
            fae.decoder.set_submodule(name, TanhGELU())
    return dit, fae.eval(), payload


def physics_loss(
    decoder: FieldDecoder,
    latent: Tensor,
    coords: Tensor,
    chunk: int = 128,
) -> Tensor:
    """Compute the mean squared Burgers residual and its first latent gradient.

    Args:
        decoder: Frozen pointwise field decoder for this latent space.
        latent: Differentiable floating-point endpoint tokens [batch, slots, width].
        coords: Floating-point (time, space) query points [queries, 2] on the
            latent's device, sampled by the caller in the unit square.
        chunk: Maximum number of queries in one decoder differentiation graph.

    Returns:
        Scalar mean over samples and all queries. Backpropagation propagates
        its exact first derivative to upstream parameters. Decoder parameters
        and query coordinates are treated as fixed.
    """
    if latent.ndim != 3 or not latent.requires_grad or latent.numel() == 0:
        raise ValueError(
            f"Expected nonempty differentiable latent [B,L,D], got {latent.shape}."
        )
    if coords.ndim != 2 or coords.size(-1) != 2 or not len(coords) or chunk < 1:
        raise ValueError(
            f"Expected nonempty coords [Q,2] and chunk > 0, got {coords.shape}, {chunk}."
        )

    endpoint = latent.detach().requires_grad_()
    gradient = torch.zeros_like(endpoint)
    value = latent.new_zeros(())
    count = len(latent) * len(coords)
    for points in coords.split(chunk):
        values, jacobian, curvature = derivatives(
            decoder,
            endpoint,
            points,
            training=True,
        )
        residual = coordinate_residual(values, jacobian, curvature)
        partial = residual.square().sum() / count
        gradient.add_(torch.autograd.grad(partial, endpoint)[0])
        value.add_(partial.detach())

    if not (value.isfinite() & gradient.isfinite().all()).item():
        raise FloatingPointError("Nonfinite Burgers residual or endpoint gradient.")
    # Attach the accumulated vector-Jacobian product once. Decoder graphs can
    # be freed per chunk and the Euler suffix is traversed only once.
    return value + ((latent - latent.detach()) * gradient).sum()
