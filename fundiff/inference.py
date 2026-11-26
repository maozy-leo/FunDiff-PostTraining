"""Inference from a coarse observation alone, with optional stochastic sampling."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from .checkpoints import load_fae, restore_model
from .data import resize
from .models.coordinate import FieldDecoder
from .models.factory import GRID_DIFFUSION, ModelSpec
from .physics import coordinate_residual, coordinates, derivatives, grid_residual
from .sampling import GridDiffusion, integrate


@dataclass(frozen=True)
class SamplingConfig:
    """Euler/DDIM steps, decoder chunk size and optional grid diffusion guidance."""

    steps: int = 100
    chunk: int = 64
    sampler: str = "ddim"
    obs_weight: float = 0.0
    pde_weight: float = 0.0

    def __post_init__(self) -> None:
        if min(self.steps, self.chunk) < 1 or self.sampler not in ("ddim", "ddpm"):
            raise ValueError(f"Invalid sampling configuration: {self}")


def decode_grid(
    decoder: FieldDecoder,
    latent: Tensor,
    template: Tensor,
    chunk: int,
) -> tuple[Tensor, Tensor]:
    """Decode predictions and automatic-differentiation residuals on a [B,1,T,X] grid."""
    predictions, residuals = [], []
    for coords in coordinates(template).split(chunk):
        values, jacobian, xx = derivatives(decoder, latent, coords)
        predictions.append(values.detach())
        residuals.append(coordinate_residual(values, jacobian, xx).detach())
    return tuple(
        torch.cat(parts, dim=1).reshape_as(template) for parts in (predictions, residuals)
    )


class Reconstructor:
    """Load a model once for repeated reconstructions of coarse float32 fields."""

    def __init__(
        self,
        checkpoint: Path,
        fae: Path | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        """Load inference weights and the paired frozen FAE when using a DiT."""
        self.device = torch.device(device)
        self.model, saved = restore_model(checkpoint, self.device)
        self.spec = ModelSpec(**saved["spec"])
        self.train_split = saved["run"]["split"]
        self.autoencoder = self.model if self.spec.method == "fae" else None
        if self.spec.method == "dit":
            if fae is None:
                raise ValueError("DiT inference requires its paired FAE checkpoint.")
            self.autoencoder, _ = load_fae(
                fae,
                self.spec,
                self.device,
                saved["fae_hash"],
            )
        self.schedule = (
            GridDiffusion().to(self.device) if self.spec.method in GRID_DIFFUSION else None
        )

    @torch.no_grad()
    def __call__(
        self,
        observed: Tensor,
        shape: tuple[int, int] = (200, 200),
        config: SamplingConfig = SamplingConfig(),
    ) -> tuple[Tensor, Tensor]:
        """Reconstruct on a regular grid covering the normalized physical domain.

        Args:
            observed: Coarse observations, float32 [batch,1,time,space].
            shape: Requested output (time, space) dimensions.
            config: Euler/DDIM steps, guidance weights and query chunk size.

        Returns:
            Reconstructed values and signed Burgers residuals, each [B,1,T,X].
        """
        if observed.ndim != 4 or observed.size(1) != 1 or observed.dtype != torch.float32:
            raise ValueError(
                f"Expected float32 observations [B,1,T,X], got {observed.shape}, {observed.dtype}."
            )
        if len(shape) != 2 or min(shape) < 2:
            raise ValueError(f"Expected two output axes of length at least two, got {shape}.")
        observed = observed.to(self.device)
        template = observed.new_empty((len(observed), 1, *shape))
        if self.autoencoder is not None:
            latent = self.autoencoder.encoder(observed)
            if self.spec.method == "dit":
                latent = integrate(
                    self.model,
                    torch.randn_like(latent),
                    latent,
                    config.steps,
                )
            return decode_grid(
                self.autoencoder.decoder,
                latent,
                template,
                config.chunk,
            )

        context = resize(observed, (self.spec.grid_size, self.spec.grid_size))
        if self.spec.method == "cvit":
            return decode_grid(
                self.model.decoder,
                self.model.encoder(context),
                template,
                config.chunk,
            )
        if self.schedule is None:
            prediction = self.model(context)
        else:
            prediction = self.schedule.sample(
                self.model,
                torch.randn_like(context),
                context,
                config.sampler,
                config.steps,
                config.obs_weight,
                config.pde_weight,
            )
        prediction = resize(prediction, shape)
        return prediction, grid_residual(prediction)
