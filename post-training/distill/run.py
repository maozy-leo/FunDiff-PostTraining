"""Generate teacher pairs, train a student and reconstruct with one DiT forward."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import load_pair
from distill.cache import generate_cache
from distill.training import student_endpoint, train_student
from fundiff.checkpoints import save_atomic
from fundiff.data import DEFAULT_DATA


@torch.no_grad()
def predict(args: argparse.Namespace) -> None:
    """Decode one-step predictions on user-supplied physical coordinates.

    Args:
        args: Student and paired FAE paths, float32 tensor files for coarse
            observations [B,1,T,X] and physical coordinates [Q,2] ordered (t,x).
            Optional explicit noise [B,L,D] supports paired comparisons.

    Returns:
        None. Saves a dictionary of endpoint latents [B,L,D] and values [B,Q].
    """
    if args.chunk < 1:
        raise ValueError(f"Expected a positive decoder chunk, got {args.chunk}.")
    if args.output.exists():
        raise FileExistsError(f"Prediction output already exists: {args.output}")
    device = torch.device(args.device)
    student, fae, saved = load_pair(args.student, args.fae, device)
    if saved.get("post_training", {}).get("method") != "distill":
        raise ValueError(f"Expected a one-step distilled student at {args.student}.")
    observed = torch.load(args.observed, map_location="cpu", weights_only=True)
    coords = torch.load(args.coords, map_location="cpu", weights_only=True)
    if not isinstance(observed, torch.Tensor) or observed.ndim != 4 or observed.size(1) != 1:
        raise ValueError("Expected an observation tensor [B,1,T,X].")
    if not isinstance(coords, torch.Tensor) or coords.ndim != 2 or coords.size(1) != 2:
        raise ValueError("Expected a coordinate tensor [Q,2].")
    if any(tensor.numel() == 0 or tensor.dtype != torch.float32 for tensor in (coords, observed)):
        raise ValueError("Expected nonempty float32 coordinates and observations.")
    if not observed.isfinite().all() or not ((coords >= 0) & (coords <= 1)).all():
        raise ValueError("Expected finite observations and finite coordinates in [0,1].")

    condition = fae.encoder(observed.to(device))
    if args.noise is None:
        generator = torch.Generator().manual_seed(args.seed)
        noise = torch.randn(condition.shape, generator=generator)
    else:
        noise = torch.load(args.noise, weights_only=True, map_location="cpu")
        if not isinstance(noise, torch.Tensor) or noise.shape != condition.shape:
            raise ValueError(f"Expected noise tensor with shape {tuple(condition.shape)}.")
        if noise.dtype != torch.float32 or not noise.isfinite().all():
            raise ValueError("Expected finite float32 noise.")
    latent = student_endpoint(student, noise.to(device), condition)
    values = torch.cat(
        [fae.decoder(latent, points.to(device)).cpu() for points in coords.split(args.chunk)],
        dim=1,
    )
    save_atomic({"latent": latent.cpu(), "values": values}, args.output, should_replace=False)


def parse_args() -> argparse.Namespace:
    """Parse and validate the selected distillation operation's CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    cache = commands.add_parser(
        "cache",
        help="Cache teacher targets for fixed condition/noise pairs.",
    )
    train = commands.add_parser("train", help="Optimize a one-step student from cached targets.")
    infer = commands.add_parser(
        "predict",
        help="Reconstruct at coordinates with one student forward.",
    )
    for command in (cache, train, infer):
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--output", type=Path, required=True)
    for command in (cache, train):
        command.add_argument(
            "--dit",
            type=Path,
            required=True,
            help="Original teacher DiT.",
        )
        command.add_argument("--batch-size", type=int, default=8)
    cache.add_argument("--fae", type=Path, required=True)
    cache.add_argument("--data", type=Path, default=DEFAULT_DATA)
    cache.add_argument("--flow-steps", type=int, default=100)
    cache.add_argument(
        "--factors",
        type=int,
        nargs="+",
        default=[5],
    )
    cache.add_argument("--noise-level", type=float, default=0.0)
    cache.add_argument(
        "--draws",
        type=int,
        default=2,
        help="Noises per fixed condition.",
    )
    cache.add_argument("--samples", type=int, help="Number of leading training trajectories.")
    cache.set_defaults(action=generate_cache)

    train.add_argument("--fae", type=Path, help="Paired FAE, required when using a physics loss.")
    train.add_argument("--cache", type=Path, required=True)
    train.add_argument(
        "--steps",
        required=True,
        type=int,
        help="Target updates in this stage.",
    )
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--pde-weight", type=float, default=0.0)
    train.add_argument(
        "--warmup-steps",
        type=int,
        default=0,
        help="Linear PDE weight ramp length.",
    )
    train.add_argument("--queries", type=int, default=256)
    train.add_argument("--chunk", type=int, default=128)
    train.add_argument("--save-every", type=int, default=100)
    train.add_argument("--log-every", type=int, default=50)
    parent = train.add_mutually_exclusive_group()
    parent.add_argument(
        "--resume",
        type=Path,
        help="Resume this stage from its output checkpoint.",
    )
    parent.add_argument(
        "--init-from",
        type=Path,
        help="Fork a pure student's state into a new stage.",
    )
    train.set_defaults(action=train_student)

    infer.add_argument("--student", type=Path, required=True)
    infer.add_argument("--fae", type=Path, required=True)
    infer.add_argument(
        "--observed",
        type=Path,
        required=True,
        help="Float32 tensor [B,1,T,X].",
    )
    infer.add_argument(
        "--coords",
        type=Path,
        required=True,
        help="Float32 tensor [Q,2] in [0,1].",
    )
    infer.add_argument("--noise", type=Path, help="Explicit float32 noise tensor [B,L,D].")
    infer.add_argument("--chunk", type=int, default=1024)
    infer.set_defaults(action=predict)
    return parser.parse_args()


if __name__ == "__main__":
    options = parse_args()
    options.action(options)
