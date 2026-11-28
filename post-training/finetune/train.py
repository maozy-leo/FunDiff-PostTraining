"""Train a partial or low-rank DiT update using endpoint Burgers physics."""

import argparse
import fcntl
import math
import sys
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_pair, physics_loss
from fundiff.checkpoints import fingerprint, read_checkpoint, save_atomic
from fundiff.data import DEFAULT_DATA, load_fields, observe
from fundiff.models.coordinate import FieldDecoder
from fundiff.training_log import training_logger

from finetune.adaptation import Adaptation, truncated_euler


def parse_args() -> argparse.Namespace:
    """Parse job paths, optimizer controls and the physics sampling budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("partial", "lora"))
    parser.add_argument(
        "--dit",
        type=Path,
        required=True,
        help="Original paired DiT.",
    )
    parser.add_argument(
        "--fae",
        type=Path,
        required=True,
        help="Original frozen FAE.",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Native merged checkpoint.",
    )
    parser.add_argument("--resume", action="store_true", help="Continue from --output.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--scope", choices=("block-head", "head", "matched"))
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=8.0)
    parser.add_argument(
        "--steps",
        type=int,
        required=True,
        help="Total post-training updates.",
    )
    parser.add_argument("--flow-steps", type=int, default=100)
    parser.add_argument("--backprop-steps", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--factors",
        type=int,
        nargs="+",
        default=[1, 2, 5],
    )
    parser.add_argument(
        "--queries",
        type=int,
        default=256,
        help="Physics points per field.",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=128,
        help="Physics points per decoder graph.",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lambda-weight", type=float, default=1e-4)
    parser.add_argument(
        "--lambda-obs",
        type=float,
        default=0.0,
        help="Clean observation MSE weight.",
    )
    parser.add_argument(
        "--train-limit",
        type=int,
        help="Use only the first N training trajectories.",
    )
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.scope = args.scope or ("matched" if args.method == "lora" else "block-head")
    if args.method == "lora" and args.scope != "matched":
        parser.error("LoRA uses --scope matched (the three specified weight matrices).")
    positive_counts = (
        args.steps, args.batch_size, args.queries, args.chunk, args.save_every,
        args.log_every, *args.factors,
    )
    if min(positive_counts) < 1 or (args.train_limit is not None and args.train_limit < 1):
        parser.error("Counts, downsampling factors and --train-limit must be positive.")
    if not 1 <= args.backprop_steps <= args.flow_steps:
        parser.error("Expected 1 <= --backprop-steps <= --flow-steps.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Expected a finite positive --lr.")
    weights = (args.lambda_weight, args.lambda_obs)
    if any(not math.isfinite(value) or value < 0 for value in weights):
        parser.error("Expected finite, nonnegative --lambda-weight and --lambda-obs.")
    return args


def observation_loss(
    decoder: FieldDecoder,
    endpoint: Tensor,
    observed: Tensor,
    fine_shape: tuple[int, int],
    factor: int,
    indices: Tensor,
) -> Tensor:
    """Estimate clean observation error at actual sampled fine-grid lattice sites.

    Args:
        decoder: Frozen coordinate decoder.
        endpoint: Final float tokens [batch, slots, width].
        observed: Clean float values [batch, 1, coarse_time, coarse_space].
        fine_shape: Original grid sizes (time, space) using both unit endpoints.
        factor: Stride in the observation operator along both axes.
        indices: Uniformly sampled flattened coarse-grid indices [queries], int64.

    Returns:
        Scalar MSE of decoded values at the sampled observed locations.
    """
    height, width = fine_shape
    if min(height, width) < 2:
        raise ValueError(f"Expected both fine-grid dimensions >= 2, got {fine_shape}.")
    time = indices.div(observed.size(-1), rounding_mode="floor") * factor / (height - 1)
    space = indices.remainder(observed.size(-1)) * factor / (width - 1)
    coords = torch.stack((time, space), dim=-1).to(endpoint)
    return F.mse_loss(decoder(endpoint, coords), observed.flatten(1)[:, indices])


class FineTuningRun:
    """Own paired models, original-weight references, optimizer and training split."""

    def __init__(self, args: argparse.Namespace) -> None:
        """Prepare the models and training split for a new or continued run.

        Args:
            args: Validated run configuration returned by parse_args.
        """
        self.args = args
        self.device = torch.device(args.device)
        torch.manual_seed(args.seed)
        dit, self.fae, metadata = load_pair(args.dit, args.fae, self.device)
        if metadata.get("post_training", {}).get("method") == "distill":
            raise ValueError("Expected a multi-step velocity DiT, got a one-step student.")
        self.spec = metadata["spec"]
        self.fae_hash = metadata["fae_hash"]
        self.parent_run = metadata["run"]
        self.parent_step = metadata["step"]
        runtime_options = {
            "dit", "fae", "data", "output", "resume", "device", "steps", "save_every", "log_every",
        }
        self.settings = {
            name: value for name, value in vars(args).items() if name not in runtime_options
        }
        self.settings.update(
            dit_sha256=fingerprint(args.dit),
            data_sha256=fingerprint(args.data),
        )
        self.adaptation = Adaptation(
            dit,
            args.method,
            args.scope,
            args.rank,
            args.alpha,
        )
        self.optimizer = torch.optim.Adam(self.adaptation.trainable.values(), lr=args.lr)
        self.step = 0
        if args.resume:
            self.restore(args.output)

        split = self.parent_run["split"]
        if args.train_limit is not None and args.train_limit > split:
            raise ValueError(
                f"Expected train_limit <= original split {split}, got {args.train_limit}."
            )
        self.fields = load_fields(args.data, split, train=True)[: args.train_limit]
        patch = self.fae.encoder.config.patch
        for factor in args.factors:
            coarse_shape = tuple(math.ceil(size / factor) for size in self.fields.shape[-2:])
            if any(size % patch for size in coarse_shape):
                raise ValueError(
                    f"Factor {factor} produces grid {coarse_shape}. "
                    f"Each observed dimension must be a multiple of the FAE patch size {patch}."
                )

    def restore(self, path: Path) -> None:
        """Resume the trainable factors or weights and Adam moments from this run.

        Args:
            path: Native post-training checkpoint including adaptation state.
        """
        state = read_checkpoint(path)
        saved = state.get("post_training", {})
        if saved.get("settings") != self.settings or state["fae_hash"] != self.fae_hash:
            raise ValueError(f"Checkpoint parents or fine-tuning settings differ at {path}.")
        self.adaptation.restore(saved["trainable"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.step = state["step"]

    def save(self, path: Path) -> None:
        """Atomically save a native inference model and lossless continuation state.

        Args:
            path: Destination checkpoint, replaced at subsequent saves.
        """
        payload = {
            "format": 1,
            "spec": self.spec,
            "run": self.parent_run,
            "step": self.step,
            "fae_hash": self.fae_hash,
            "model": self.adaptation.merged_state(),
            "ema": None,
            "post_training": {
                "method": self.args.method,
                "settings": self.settings,
                "parent_step": self.parent_step,
                "trainable": {
                    name: parameter.detach()
                    for name, parameter in self.adaptation.trainable.items()
                },
                "optimizer": self.optimizer.state_dict(),
            },
        }
        save_atomic(payload, path)

    def update(self) -> dict[str, float]:
        """Sample observations and noise, integrate the DiT and take one optimizer step.

        Returns:
            Scalar metrics before the update, including the Euclidean gradient norm.
        """
        args = self.args
        # Per-step CPU draws pair conditions/noise across methods and devices.
        generator = torch.Generator().manual_seed((args.seed + self.step) % (2**63))
        batch_ids = torch.randint(len(self.fields), (args.batch_size,), generator=generator)
        factor = args.factors[int(torch.randint(len(args.factors), (), generator=generator))]
        observed = observe(self.fields[batch_ids], factor).to(self.device)
        with torch.no_grad():
            condition = self.fae.encoder(observed)
        noise = torch.randn(condition.shape, generator=generator).to(condition)
        endpoint = truncated_euler(
            self.adaptation.model,
            noise,
            condition,
            args.flow_steps,
            args.backprop_steps,
        )

        coords = torch.rand((args.queries, 2), generator=generator).to(endpoint)
        residual = physics_loss(
            self.fae.decoder,
            endpoint,
            coords,
            chunk=args.chunk,
        )
        mismatch = residual.new_zeros(())
        if args.lambda_obs:
            indices = torch.randint(observed[0].numel(), (args.queries,), generator=generator)
            mismatch = observation_loss(
                self.fae.decoder,
                endpoint,
                observed,
                tuple(self.fields.shape[-2:]),
                factor,
                indices.to(self.device),
            )
        penalty = self.adaptation.weight_penalty()
        total = residual + args.lambda_weight * penalty + args.lambda_obs * mismatch
        if not torch.isfinite(total).item():
            raise FloatingPointError(f"Nonfinite loss at update {self.step + 1}.")

        self.optimizer.zero_grad(set_to_none=True)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.adaptation.trainable.values(),
            float("inf"),
            error_if_nonfinite=True,
        )
        self.optimizer.step()
        self.step += 1
        metrics = {
            "loss": total.item(),
            "pde_mse": residual.item(),
            "weight_displacement": penalty.item(),
            "grad_norm": norm.item(),
        }
        if args.lambda_obs:
            metrics["observation_mse"] = mismatch.item()
        return metrics


def main() -> None:
    """Train to the requested update count and save a merged native DiT checkpoint."""
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = Path(f"{args.output}.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.output.exists() != args.resume:
            raise ValueError(
                f"Use a fresh --output to start, or --resume with an existing {args.output}."
            )
        run = FineTuningRun(args)
        if args.steps < run.step:
            raise ValueError(f"Expected --steps >= restored step {run.step}, got {args.steps}.")

        with training_logger(Path(f"{args.output}.train.log"), rank=0) as logger:
            logger.info(
                "method=%s scope=%s trainable=%d start_step=%d target=%d settings=%s",
                args.method,
                args.scope,
                sum(value.numel() for value in run.adaptation.trainable.values()),
                run.step,
                args.steps,
                run.settings,
            )
            while run.step < args.steps:
                metrics = run.update()
                if run.step == 1 or run.step % args.log_every == 0 or run.step == args.steps:
                    details = " ".join(f"{name}={value:.7g}" for name, value in metrics.items())
                    logger.info("step=%d %s", run.step, details)
                if run.step % args.save_every == 0 or run.step == args.steps:
                    run.save(args.output)
                    logger.info("Saved step=%d path=%s", run.step, args.output)


if __name__ == "__main__":
    main()
