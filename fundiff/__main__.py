"""Command-line training, fine-tuning and evaluation of Burgers reconstructions."""

import argparse
from pathlib import Path

import torch

from .data import DEFAULT_DATA
from .evaluation import evaluate
from .models.factory import METHODS
from .training import DEFAULT_LOG_EVERY, train


def main() -> None:
    """Parse the training or evaluation subcommand and execute it."""
    parser = argparse.ArgumentParser(prog="python -m fundiff", description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, default=DEFAULT_DATA)
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    common.add_argument("--fae", type=Path, help="Paired FAE checkpoint for DiT.")
    common.add_argument(
        "--chunk",
        type=int,
        default=64,
        help="Decoder queries per backward/forward chunk.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", parents=[common])
    training.add_argument("method", choices=METHODS)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--pde", action="store_true")
    training.add_argument("--profile", choices=("paper", "smoke"), default="paper")
    training.add_argument("--split", type=int, default=3600)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--batch-size", type=int)
    training.add_argument("--steps", type=int, default=100000)
    training.add_argument("--save-every", type=int, default=1000)
    training.add_argument(
        "--keep-all-checkpoints",
        action="store_true",
        help="Write each checkpoint to a numbered file under <output>.checkpoints.",
    )
    training.add_argument(
        "--log-every",
        type=int,
        default=DEFAULT_LOG_EVERY,
        help="Report training progress every N steps (default: %(default)s).",
    )
    training.add_argument("--queries", type=int, default=4096)
    training.add_argument("--workers", type=int, default=0)
    training.add_argument("--warmup", type=int, default=2000)
    training.add_argument("--lr", type=float)
    initialization = training.add_mutually_exclusive_group()
    initialization.add_argument(
        "--resume", type=Path, help="Continue full model and optimizer state."
    )
    initialization.add_argument(
        "--init-from", type=Path, help="Initialize a new fine-tuning run from model weights."
    )
    evaluation = commands.add_parser("evaluate", parents=[common])
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument(
        "--split", type=int, help="Defaults to the checkpoint's training split."
    )
    evaluation.add_argument("--seed", type=int, default=888)
    evaluation.add_argument("--batch-size", type=int, default=4)
    evaluation.add_argument("--factor", type=int, default=5)
    evaluation.add_argument("--noise-level", type=float, default=0.2)
    evaluation.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Euler or DDIM steps. DDPM uses the full noise schedule.",
    )
    evaluation.add_argument("--sampler", choices=("ddpm", "ddim"), default="ddim")
    evaluation.add_argument(
        "--obs-weight",
        type=float,
        default=0,
        help="DPS data guidance for grid diffusion.",
    )
    evaluation.add_argument(
        "--pde-weight",
        type=float,
        default=0,
        help="DPS PDE guidance for grid diffusion.",
    )
    evaluation.add_argument("--metric-grid", choices=("model", "data"), default="model")
    evaluation.add_argument(
        "--limit", type=int, help="Evaluate at most this many test trajectories."
    )
    evaluation.add_argument(
        "--examples",
        type=Path,
        help="Save first reconstruction and per-sample metrics to NPZ.",
    )
    evaluation.add_argument(
        "--plot",
        type=Path,
        help="Plot the first observation, target, reconstruction, error and PDE residual.",
    )
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
