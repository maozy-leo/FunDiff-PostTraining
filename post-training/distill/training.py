"""Train a one-step conditional displacement from paired rectified-flow endpoints."""

import fcntl
import math
from argparse import Namespace
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from common import load_pair, physics_loss
from distill.cache import TeacherPairs
from fundiff.checkpoints import fingerprint, read_checkpoint, restore_model, save_atomic
from fundiff.training_log import training_logger


def student_endpoint(model: nn.Module, noise: Tensor, condition: Tensor) -> Tensor:
    """Apply one conditional displacement at zero flow time.

    Args:
        model: Student DiT predicting the total latent displacement.
        noise: Initial float32 Gaussian tokens [B,L,D].
        condition: Paired float32 observation tokens [B,L,D].

    Returns:
        Student endpoint tokens [B,L,D].
    """
    time = noise.new_zeros(len(noise))
    return noise + model(noise, time, condition)


class DistillationRun:
    """Own the teacher-initialized student, paired sampler and optional PDE loss."""

    def __init__(self, args: Namespace) -> None:
        """Initialize one training stage, optionally forking or resuming a saved student.

        Args:
            args: Validated training CLI arguments including input and output paths.
        """
        self.args = args
        self.device = torch.device(args.device)
        self.pairs = TeacherPairs(args.cache)
        self.teacher_hash = fingerprint(args.dit)
        if self.pairs.manifest["dit_hash"] != self.teacher_hash:
            raise ValueError("The cache was generated from a different teacher checkpoint.")

        self.fae = None
        if args.pde_weight:
            self.student, self.fae, teacher = load_pair(args.dit, args.fae, self.device)
        else:
            self.student, teacher = restore_model(args.dit, self.device)
        if (teacher["spec"]["method"], teacher["fae_hash"]) != ("dit", self.pairs.manifest["fae_hash"]):
            raise ValueError("Expected a DiT and cache bound to the same FAE.")
        self.spec = teacher["spec"]
        self.teacher_run = teacher["run"]
        self.fae_hash = teacher["fae_hash"]
        self.student.train()
        self.optimizer = torch.optim.AdamW(self.student.parameters(), lr=args.lr, weight_decay=0.0)
        self.batch_rng = torch.Generator().manual_seed(args.seed)
        self.query_rng = torch.Generator().manual_seed(args.seed + 1)
        self.stage_step = 0
        self.start_step = 0
        self.parent_hash: str | None = None
        self.config = {
            "batch_size": args.batch_size,
            "seed": args.seed,
            "lr": args.lr,
            "pde_weight": args.pde_weight,
            "warmup_steps": args.warmup_steps,
            "queries": args.queries,
            "chunk": args.chunk,
        }
        parent = args.resume or args.init_from
        if parent is not None:
            self._restore(parent, is_resume=args.resume is not None)

    def _restore(self, path: Path, is_resume: bool) -> None:
        """Restore paired training state and establish the new stage's update counter."""
        checkpoint = read_checkpoint(path)
        metadata = checkpoint.get("post_training", {})
        if (
            metadata.get("method") != "distill"
            or metadata.get("teacher_hash") != self.teacher_hash
            or metadata.get("cache_id") != self.pairs.manifest["id"]
            or checkpoint["fae_hash"] != self.fae_hash
            or checkpoint["spec"] != self.spec
        ):
            raise ValueError(f"Expected a matching student, cache and teacher at {path}.")
        if is_resume and metadata["config"] != self.config:
            raise ValueError("--resume requires the same training configuration as its checkpoint.")
        if not is_resume and metadata["config"]["pde_weight"] != 0:
            raise ValueError("--init-from expects a pure distillation checkpoint.")
        if not is_resume and metadata["config"]["seed"] != self.args.seed:
            raise ValueError("--init-from inherits the RNG stream; use the parent's --seed.")

        self.student.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        for group in self.optimizer.param_groups:
            group["lr"] = self.args.lr
        self.batch_rng.set_state(metadata["batch_rng"])
        self.query_rng.set_state(metadata["query_rng"])
        self.stage_step = metadata["stage_step"] if is_resume else 0
        self.start_step = checkpoint["step"] - self.stage_step
        self.parent_hash = metadata["parent_hash"] if is_resume else fingerprint(path)

    def _update(self, weight: float) -> tuple[float, float]:
        """Apply one minibatch update and return latent MSE and raw PDE MSE."""
        noise, condition, target = self.pairs.sample(
            self.args.batch_size,
            self.batch_rng,
            self.device,
        )
        self.optimizer.zero_grad(set_to_none=True)
        endpoint = student_endpoint(self.student, noise, condition)
        latent_mse = F.mse_loss(endpoint, target)
        pde_mse = endpoint.new_zeros(())
        if weight:
            points = torch.rand((self.args.queries, 2), generator=self.query_rng).to(self.device)
            pde_mse = physics_loss(
                self.fae.decoder,
                endpoint,
                points,
                self.args.chunk,
            )
        loss = latent_mse + weight * pde_mse
        if not loss.isfinite().item():
            raise FloatingPointError("Nonfinite student loss.")
        loss.backward()
        nn.utils.clip_grad_norm_(self.student.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        return latent_mse.detach().item(), pde_mse.detach().item()

    def _save(self, can_replace: bool) -> None:
        """Publish native DiT weights, optimizer, provenance and exact sampling states."""
        metadata = {
            "method": "distill",
            "teacher_hash": self.teacher_hash,
            "cache_id": self.pairs.manifest["id"],
            "teacher_flow_steps": self.pairs.manifest["steps"],
            "parent_hash": self.parent_hash,
            "stage_step": self.stage_step,
            "config": self.config,
            "batch_rng": self.batch_rng.get_state(),
            "query_rng": self.query_rng.get_state(),
        }
        checkpoint = {
            "format": 1,
            "spec": self.spec,
            "run": self.teacher_run,
            "model": self.student.state_dict(),
            "step": self.start_step + self.stage_step,
            "optimizer": self.optimizer.state_dict(),
            "fae_hash": self.fae_hash,
            "ema": None,
            "post_training": metadata,
        }
        save_atomic(checkpoint, self.args.output, should_replace=can_replace)

    def run(self) -> None:
        """Train to this stage's target count, logging and atomically saving the student."""
        if self.args.steps <= self.stage_step:
            raise ValueError(f"Expected --steps > {self.stage_step} for this stage.")
        log_path = Path(f"{self.args.output}.train.log")
        can_replace = self.args.resume is not None
        with training_logger(log_path, rank=0) as logger:
            logger.info(
                "Student stage starts at update %d. Target %d.",
                self.stage_step,
                self.args.steps,
            )
            while self.stage_step < self.args.steps:
                step = self.stage_step + 1
                ramp = min(step / max(1, self.args.warmup_steps), 1.0)
                weight = self.args.pde_weight * ramp
                latent_mse, pde_mse = self._update(weight)
                self.stage_step = step
                if step == 1 or step % self.args.log_every == 0 or step == self.args.steps:
                    logger.info(
                        "stage_step=%d total_step=%d latent_mse=%.7g pde_mse=%.7g pde_weight=%.7g",
                        step,
                        self.start_step + step,
                        latent_mse,
                        pde_mse,
                        weight,
                    )
                if step % self.args.save_every == 0 or step == self.args.steps:
                    self._save(can_replace)
                    can_replace = True


def train_student(args: Namespace) -> None:
    """Validate numeric settings and run a fresh, forked or resumed training stage.

    Args:
        args: Training CLI settings including total updates within the current stage.
    """
    counts = (args.steps, args.queries, args.chunk, args.batch_size, args.save_every, args.log_every)
    if min(counts) < 1 or args.warmup_steps < 0:
        raise ValueError("Expected positive counts and nonnegative PDE warmup steps.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError(f"Expected a finite positive learning rate, got {args.lr}.")
    if not math.isfinite(args.pde_weight) or args.pde_weight < 0:
        raise ValueError(f"Expected a finite nonnegative PDE weight, got {args.pde_weight}.")
    if args.pde_weight > 0 and args.fae is None:
        raise ValueError("A positive PDE weight requires --fae pointing to the paired FAE.")
    if args.resume and args.resume.resolve() != args.output.resolve():
        raise ValueError("--resume must point to --output; use --init-from for a new stage.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with Path(f"{args.output}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume and args.output.exists():
            raise FileExistsError(f"Student output already exists: {args.output}")
        DistillationRun(args).run()
