"""Full held-out evaluation of conditional Burgers reconstructions."""

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import load_fields, resize
from .inference import Reconstructor, SamplingConfig


def plot_reconstruction(example: dict[str, np.ndarray], destination: Path) -> None:
    """Plot the first trajectory on its normalized physical coordinates.

    Args:
        example: Observed, reference, reconstructed and residual float grids [T,X].
        destination: Figure path such as a PNG or PDF.
    """
    from matplotlib.figure import Figure

    figure = Figure(figsize=(15, 3.4), layout="constrained")
    reference = example["reference"]
    lower, upper = reference.min(), reference.max()
    panels = (
        ("Observation", example["observed"], "viridis", lower, upper),
        ("Reference", reference, "viridis", lower, upper),
        ("Reconstruction", example["prediction"], "viridis", lower, upper),
        ("Absolute error", np.abs(example["prediction"] - reference), "magma", 0, None),
        ("Absolute PDE residual", np.abs(example["residual"]), "magma", 0, None),
    )
    for axes, (label, values, palette, low, high) in zip(
        figure.subplots(1, 5), panels, strict=True
    ):
        raster = axes.imshow(
            values,
            origin="lower",
            extent=(0, 1, 0, 1),
            cmap=palette,
            vmin=low,
            vmax=high,
        )
        axes.set(title=label, xlabel="x", ylabel="t")
        figure.colorbar(raster, ax=axes, shrink=0.7)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination)


@torch.no_grad()
def evaluate(args: Namespace) -> dict:
    """Evaluate every selected test sample, including the final partial batch.

    Args:
        args: CLI configuration specifying weights, data, observations and sampler.

    Returns:
        JSON-compatible aggregate metrics in fractional units.
    """
    if (
        min(
            args.batch_size,
            args.chunk,
            args.factor,
            args.steps,
        )
        <= 0
        or args.noise_level < 0
    ):
        raise ValueError(
            "Expected positive batch/chunk/factor/steps and nonnegative observation noise."
        )
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive.")
    reconstruct = Reconstructor(args.checkpoint, args.fae, args.device)
    spec = reconstruct.spec
    split = reconstruct.train_split if args.split is None else args.split
    fields = load_fields(args.data, split, train=False)[: args.limit]
    config = SamplingConfig(
        args.steps,
        args.chunk,
        args.sampler,
        args.obs_weight,
        args.pde_weight,
    )
    torch.manual_seed(args.seed)
    # Dedicated CPU generator keeps measurement noise independent of the sampler.
    measurement_rng = torch.Generator().manual_seed(args.seed)
    errors, residual_rms = [], []
    examples = {}
    for field in DataLoader(fields, batch_size=args.batch_size):
        coarse = field[:, :, :: args.factor, :: args.factor]
        observed = coarse + (0.2 * args.noise_level) * torch.randn(
            coarse.shape, generator=measurement_rng
        )
        field = field.to(reconstruct.device)
        if spec.method not in ("fae", "dit") and args.metric_grid == "model":
            field = resize(field, (spec.grid_size, spec.grid_size))
        prediction, residual = reconstruct(observed, field.shape[-2:], config)
        error = (prediction - field).flatten(1).norm(dim=1) / field.flatten(1).norm(
            dim=1
        ).clamp_min(1e-12)
        errors.append(error.cpu())
        residual_rms.append(residual.flatten(1).square().mean(1).sqrt().cpu())
        if (args.examples or args.plot) and not examples:
            examples = {
                name: value[0, 0].cpu().numpy()
                for name, value in (
                    ("observed", observed),
                    ("reference", field),
                    ("prediction", prediction),
                    ("residual", residual),
                )
            }
    errors = torch.cat(errors)
    residual_rms = torch.cat(residual_rms)
    if args.plot:
        plot_reconstruction(examples, args.plot)
    if args.examples:
        args.examples.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.examples,
            **examples,
            relative_l2=errors.numpy(),
            residual_rms=residual_rms.numpy(),
        )
    metrics = dict(
        method=spec.method,
        pde=spec.use_pde,
        samples=len(errors),
        factor=args.factor,
        noise_level=args.noise_level,
        relative_l2_mean=errors.mean().item(),
        relative_l2_std=errors.std(unbiased=False).item(),
        relative_l2_min=errors.min().item(),
        relative_l2_max=errors.max().item(),
        residual_rms_mean=residual_rms.mean().item(),
    )
    print(json.dumps(metrics, indent=2))
    return metrics
