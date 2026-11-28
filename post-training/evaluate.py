"""Evaluate conditional reconstructions with paired observations and generation noise."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np
import torch
from torch import Tensor

from common import load_pair
from fundiff.data import DEFAULT_DATA, load_fields
from fundiff.models.coordinate import Autoencoder, DiT
from fundiff.physics import coordinate_residual, coordinates, derivatives
from fundiff.sampling import integrate


Metrics = dict[str, float | None]


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def relative_l2(prediction: Tensor, reference: Tensor) -> float:
    return ((prediction - reference).norm() / reference.norm().clamp_min(1e-12)).item()


def average_metrics(rows: list[Metrics]) -> Metrics:
    """Average each metric across equally weighted rows, preserving undefined metrics.

    Args:
        rows: Per-draw or per-trajectory results with identical keys.

    Returns:
        Arithmetic means, or None for a metric undefined throughout the group.
    """
    means: Metrics = {}
    for key in rows[0]:
        values = [row[key] for row in rows if row[key] is not None]
        means[key] = fmean(values) if values else None
    return means


@dataclass
class Draw:
    """One predicted latent [1,L,D], decoded field [1,1,T,X] and synchronized timings."""

    latent: Tensor
    field: Tensor
    latent_ms: float
    reconstruction_ms: float


@dataclass
class Sampler:
    """A native DiT or distilled student with its exact paired frozen FAE."""

    dit: DiT
    fae: Autoencoder
    steps: int
    chunk: int

    def generate(
        self,
        observed: Tensor,
        noise: Tensor,
        grid: Tensor,
    ) -> Draw:
        """Time generation for one input, excluding PDE differentiation and transfers.

        Args:
            observed: Device-resident float32 coarse field [1,1,Tc,Xc].
            noise: Device-resident float32 fixed Gaussian tokens [1,L,D].
            grid: Float32 output coordinates [T,X,2] on the same device.

        Returns:
            Predicted latent, full field and elapsed milliseconds for solving the
            flow and for the entire encoding, solving and decoding operation.
        """
        synchronize(noise.device)
        start = perf_counter()
        condition = self.fae.encoder(observed)
        synchronize(noise.device)
        flow_start = perf_counter()
        latent = integrate(
            self.dit,
            noise,
            condition,
            self.steps,
        )
        synchronize(noise.device)
        flow_end = perf_counter()
        values = [
            self.fae.decoder(latent, points)
            for points in grid.reshape(-1, 2).split(self.chunk)
        ]
        field = torch.cat(values, dim=1).reshape(1, 1, *grid.shape[:2])
        synchronize(noise.device)
        end = perf_counter()
        return Draw(
            latent=latent,
            field=field,
            latent_ms=1000 * (flow_end - flow_start),
            reconstruction_ms=1000 * (end - start),
        )

    def residual_rms(self, latent: Tensor, grid: Tensor) -> float:
        """Compute the physical derivative residual on the entire reconstruction grid.

        Args:
            latent: Generated tokens [1,L,D], float32.
            grid: Normalized physical coordinates [T,X,2], float32.

        Returns:
            Scalar RMS of the pointwise viscous Burgers residual.
        """
        flat_points = grid.reshape(-1, 2)
        squared_sum = latent.new_zeros(())
        for points in flat_points.split(self.chunk):
            values, jacobian, curvature = derivatives(self.fae.decoder, latent, points)
            residual = coordinate_residual(values, jacobian, curvature)
            squared_sum += residual.square().sum()
        return (squared_sum / len(flat_points)).sqrt().item()


@dataclass
class Case:
    """One reference [1,1,T,X], its coarse observation and full-grid observed mask."""

    reference: Tensor
    observed: Tensor
    is_observed: Tensor
    grid: Tensor

    @classmethod
    def from_field(
        cls,
        reference: Tensor,
        trajectory: int,
        args: argparse.Namespace,
    ) -> "Case":
        """Prepare a fixed observation for a held-out reference trajectory.

        Args:
            reference: Device-resident float32 reference field [1,1,T,X].
            trajectory: Absolute zero-based index in the source dataset.
            args: Downsampling factor, noise level and experiment seed.

        Returns:
            Observation, full-grid mask and regular decoder query points.
        """
        coarse = reference[:, :, ::args.factor, ::args.factor]
        measurement = torch.randn(coarse.shape, generator=generator(args.seed, trajectory, 0))
        observed = coarse + 0.2 * args.noise_level * measurement.to(reference.device)
        is_observed = torch.zeros_like(reference, dtype=torch.bool)
        is_observed[:, :, ::args.factor, ::args.factor] = True
        grid = coordinates(reference).reshape(*reference.shape[-2:], 2)
        return cls(
            reference=reference,
            observed=observed,
            is_observed=is_observed,
            grid=grid,
        )

    def score(self, draw: Draw, sampler: Sampler) -> Metrics:
        """Measure field fidelity, observation consistency and physical accuracy.

        Args:
            draw: One decoded reconstruction [1,1,T,X] and its latent.
            sampler: Associated decoder used to measure continuous residuals.

        Returns:
            Per-draw scalar metrics. The unobserved error is undefined at factor one.
        """
        field = draw.field
        missing = ~self.is_observed
        # Burgers space is periodic. Magnitudes suffice because grid spacing
        # cancels in the predicted/reference slope ratio.
        def peak_slope(values: Tensor) -> Tensor:
            return (values - values.roll(1, -1)).abs().amax(dim=-1).mean()

        observed_error = field[self.is_observed] - self.observed.flatten()
        return {
            "relative_l2": relative_l2(field, self.reference),
            "unobserved_relative_l2": (
                relative_l2(field[missing], self.reference[missing]) if missing.any() else None
            ),
            "observation_rmse": observed_error.square().mean().sqrt().item(),
            "residual_rms": sampler.residual_rms(draw.latent, self.grid),
            "front_peak_slope_ratio": (
                peak_slope(field) / peak_slope(self.reference).clamp_min(1e-12)
            ).item(),
            "latent_ms": draw.latent_ms,
            "reconstruction_ms": draw.reconstruction_ms,
        }


def generator(seed: int, trajectory: int, draw: int) -> torch.Generator:
    """Create an independent CPU stream indexed by dataset trajectory and draw.

    Args:
        seed: Nonnegative experiment seed common to all compared methods.
        trajectory: Absolute zero-based trajectory index in the original MAT file.
        draw: Zero for measurement noise, positive index for generation noise.

    Returns:
        Seeded CPU generator, independent of evaluation order and requested subset.
    """
    sequence = np.random.SeedSequence([seed, trajectory, draw])
    return torch.Generator().manual_seed(int(sequence.generate_state(1, dtype=np.uint64)[0]))


def field_variance(fields: list[Tensor], mask: Tensor) -> float | None:
    """Average the within-condition sample variance over selected output sites.

    Args:
        fields: Repeated predictions for the same observation, each float32 [1,1,T,X].
        mask: Boolean [1,1,T,X] identifying the spatial and temporal sites to score.

    Returns:
        Mean unbiased variance across sites, undefined for fewer than two
        draws or an empty mask.
    """
    if len(fields) < 2 or not mask.any():
        return None
    return torch.stack([field[mask] for field in fields]).var(dim=0).mean().item()


def validate_destinations(args: argparse.Namespace) -> None:
    """Prevent reports or exported examples from overwriting models or source data.

    Args:
        args: Input checkpoint and dataset paths, JSON and optional NPZ destinations.

    Raises:
        ValueError: If outputs alias an input or one another.
    """
    protected = [path.resolve() for path in (args.dit, args.fae, args.data, args.teacher) if path]
    for path in (args.output, args.example):
        if path is None:
            continue
        destination = path.resolve()
        for existing in protected:
            if destination == existing or (
                destination.exists() and existing.exists() and destination.samefile(existing)
            ):
                raise ValueError(f"Output {path} conflicts with {existing}. Choose distinct paths.")
        protected.append(destination)


def load_sampler(
    path: Path,
    fae_path: Path,
    requested_steps: int | None,
    args: argparse.Namespace,
) -> tuple[Sampler, int]:
    """Restore a paired sampler and choose the flow length from its export metadata.

    Args:
        path: Native DiT checkpoint, optionally exported by post-training.
        fae_path: FAE checkpoint with the digest stored in the DiT checkpoint.
        requested_steps: Explicit Euler count, or None for the model default.
        args: Evaluation arguments containing device and query chunk size.

    Returns:
        Restored sampler and number of training trajectories in the base run.
    """
    dit, fae, payload = load_pair(path, fae_path, torch.device(args.device))
    is_student = payload.get("post_training", {}).get("method") == "distill"
    if is_student and requested_steps not in (None, 1):
        raise ValueError(f"Distilled checkpoint {path} requires --steps 1.")
    steps = requested_steps or (1 if is_student else 100)
    sampler = Sampler(
        dit=dit,
        fae=fae,
        steps=steps,
        chunk=args.chunk,
    )
    return sampler, int(payload["run"]["split"])


def evaluate_case(
    case: Case,
    trajectory: int,
    samplers: dict[str, Sampler],
    args: argparse.Namespace,
    is_first: bool,
) -> dict[str, Metrics]:
    """Compare one or two samplers on exactly matched draws from one condition.

    Args:
        case: One held-out reference and fixed coarse observation.
        trajectory: Absolute index used to choose deterministic Gaussian draws.
        samplers: Candidate model and optional reference teacher.
        args: Evaluation configuration, including the number of independent draws.
        is_first: Warm up the models and optionally export a matched example.

    Returns:
        Metrics averaged over draws for each model and their paired discrepancies.
    """
    by_draw: dict[str, list[Metrics]] = {name: [] for name in samplers}
    if args.teacher:
        by_draw["paired"] = []
    predictions: dict[str, list[Tensor]] = {name: [] for name in samplers}

    for repeat in range(1, args.repeats + 1):
        noise = torch.randn(
            samplers["model"].dit.position.shape,
            generator=generator(args.seed, trajectory, repeat),
        ).to(args.device)
        draws: dict[str, Draw] = {}
        for name, sampler in samplers.items():
            if is_first and repeat == 1:
                sampler.generate(case.observed, noise, case.grid)  # Untimed warm-up.
            draw = sampler.generate(case.observed, noise, case.grid)
            by_draw[name].append(case.score(draw, sampler))
            predictions[name].append(draw.field)
            draws[name] = draw

        if args.teacher:
            prediction, target = draws["model"], draws["teacher"]
            by_draw["paired"].append({
                "latent_mse": (prediction.latent - target.latent).square().mean().item(),
                "field_relative_l2": relative_l2(prediction.field, target.field),
            })
        if args.example and is_first and repeat == 1:
            args.example.parent.mkdir(parents=True, exist_ok=True)
            with args.example.open("wb") as destination:
                np.savez_compressed(
                    destination,
                    reference=case.reference.squeeze().cpu().numpy(),
                    observed=case.observed.squeeze().cpu().numpy(),
                    trajectory=trajectory,
                    **{
                        name: draw.field.squeeze().cpu().numpy()
                        for name, draw in draws.items()
                    },
                )

    results = {name: average_metrics(rows) for name, rows in by_draw.items()}
    for name, fields in predictions.items():
        results[name]["unobserved_conditional_variance"] = field_variance(fields, ~case.is_observed)
        results[name]["conditional_variance"] = field_variance(
            fields, torch.ones_like(case.is_observed)
        )
    return results


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> dict:
    """Evaluate held-out trajectories with fixed measurement and sampler noise.

    Args:
        args: Parsed evaluation configuration, including the held-out offset and
            optional teacher to compare under the same inputs.

    Returns:
        JSON-compatible settings, per-trajectory metrics and equally weighted
        trajectory averages. Repeated draws are averaged within each trajectory.
    """
    if min(args.factor, args.chunk, args.repeats) < 1:
        raise ValueError("Expected positive factor, chunk and repeats.")
    has_invalid_noise = not math.isfinite(args.noise_level) or args.noise_level < 0
    if min(args.offset, args.seed) < 0 or has_invalid_noise:
        raise ValueError("Expected nonnegative offset, seed and finite observation noise level.")
    counts = (args.limit, args.steps, args.teacher_steps)
    if any(value is not None and value < 1 for value in counts):
        raise ValueError("Expected positive limit and Euler step counts.")
    validate_destinations(args)

    model, split = load_sampler(
        args.dit,
        args.fae,
        args.steps,
        args,
    )
    samplers = {"model": model}
    if args.teacher:
        teacher, teacher_split = load_sampler(
            args.teacher,
            args.fae,
            args.teacher_steps,
            args,
        )
        if split != teacher_split:
            raise ValueError(f"Inconsistent train splits: model={split}, teacher={teacher_split}.")
        samplers["teacher"] = teacher

    held_out = load_fields(args.data, split, train=False)
    stop = len(held_out) if args.limit is None else args.offset + args.limit
    if not 0 <= args.offset < stop <= len(held_out):
        raise ValueError(f"Requested held-out slice [{args.offset}:{stop}] of {len(held_out)}.")
    cases: list[dict] = []
    summaries: dict[str, list[Metrics]] = {name: [] for name in samplers}
    if args.teacher:
        summaries["paired"] = []

    for index in range(args.offset, stop):
        trajectory = split + index
        reference = held_out[index:index + 1].to(args.device)
        case = Case.from_field(reference, trajectory, args)
        results = evaluate_case(
            case,
            trajectory,
            samplers,
            args,
            is_first=index == args.offset,
        )
        for name, metrics in results.items():
            summaries[name].append(metrics)
        cases.append({"trajectory": trajectory, **results})

    return {
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "train_split": split,
        "steps_used": {name: sampler.steps for name, sampler in samplers.items()},
        "trajectories": cases,
        "mean": {name: average_metrics(rows) for name, rows in summaries.items()},
    }


def main() -> None:
    """Evaluate models specified on the command line and write the metrics report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dit", type=Path, required=True)
    parser.add_argument("--fae", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--steps", type=int, help="Default 1 for a student, 100 for other DiTs.")
    parser.add_argument("--teacher-steps", type=int)
    parser.add_argument("--factor", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--noise-level", type=float, default=0.0)
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Offset within the held-out set.",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--seed", type=int, default=888)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--example", type=Path, help="Save first matched draw as an NPZ.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = evaluate(args)
    serialized = json.dumps(results, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized + "\n")
    print(json.dumps(results["mean"], indent=2))


if __name__ == "__main__":
    main()
