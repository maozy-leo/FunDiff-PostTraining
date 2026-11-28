"""Disk-backed, deterministic pairs for conditional one-step distillation."""

import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import torch
from torch import Tensor

from common import load_pair
from fundiff.checkpoints import fingerprint
from fundiff.data import load_fields, observe
from fundiff.sampling import integrate


def create_array(directory: Path, name: str, shape: tuple[int, ...]) -> np.memmap:
    """Create a float32, NumPy-compatible array at directory/name.npy."""
    return np.lib.format.open_memmap(
        directory / f"{name}.npy",
        mode="w+",
        dtype=np.float32,
        shape=shape,
    )


@torch.no_grad()
def generate_cache(args: Namespace) -> None:
    """Encode training observations and publish their paired teacher endpoints.

    Args:
        args: Cache CLI options, including paired checkpoints, observation factors,
            trajectory count, draws per condition, seed and Euler step count.

    Returns:
        None. Writes condition [C,L,D], noise and endpoint [C,J,L,D] arrays.
        C is the number of training trajectories times the number of factors;
        J is the number of independent noises drawn for each fixed observation.
    """
    counts = (args.draws, args.flow_steps, args.batch_size, *args.factors)
    if min(counts) < 1:
        raise ValueError("Expected positive draws, flow steps, batch size and factors.")
    if len(set(args.factors)) != len(args.factors):
        raise ValueError(f"Expected distinct factors, got {args.factors}.")
    if not np.isfinite(args.noise_level) or args.noise_level < 0:
        raise ValueError(f"Expected a nonnegative finite noise level, got {args.noise_level}.")
    if args.output.exists():
        raise FileExistsError(f"Cache destination already exists: {args.output}")

    device = torch.device(args.device)
    teacher, fae, checkpoint = load_pair(args.dit, args.fae, device)
    if checkpoint.get("post_training", {}).get("method") == "distill":
        raise ValueError("A one-step student cannot serve as a multi-step velocity teacher.")
    split = checkpoint["run"]["split"]
    count = split if args.samples is None else args.samples
    if not 1 <= count <= split:
        raise ValueError(f"Expected samples in [1,{split}], got {count}.")
    fields = load_fields(args.data, split, train=True)[:count]
    condition_count = count * len(args.factors)
    token_shape = tuple(teacher.position.shape[1:])
    condition_shape = (condition_count, *token_shape)
    pair_shape = (condition_count, args.draws, *token_shape)

    manifest = {
        "version": 1,
        "id": uuid4().hex,
        "dit_hash": fingerprint(args.dit),
        "fae_hash": checkpoint["fae_hash"],
        "data_hash": fingerprint(args.data),
        "split": split,
        "trajectory_count": count,
        "factors": args.factors,
        "noise_level": args.noise_level,
        "draws": args.draws,
        "seed": args.seed,
        "steps": args.flow_steps,
        "batch_size": args.batch_size,
        "token_shape": list(token_shape),
    }
    latent_rng = torch.Generator().manual_seed(args.seed)
    measurement_rng = torch.Generator().manual_seed(args.seed + 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Incomplete caches never appear at the requested destination.
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        directory = Path(temporary)
        conditions = create_array(directory, "condition", condition_shape)
        noises = create_array(directory, "noise", pair_shape)
        endpoints = create_array(directory, "endpoint", pair_shape)
        for factor_index, factor in enumerate(args.factors):
            for start in range(0, count, args.batch_size):
                stop = min(start + args.batch_size, count)
                block = slice(factor_index * count + start, factor_index * count + stop)
                observed = observe(fields[start:stop], factor)
                if args.noise_level:
                    observation_noise = torch.randn(observed.shape, generator=measurement_rng)
                    observed = observed + (0.2 * args.noise_level) * observation_noise
                condition = fae.encoder(observed.to(device))
                conditions[block] = condition.cpu().numpy()
                for draw in range(args.draws):
                    noise = torch.randn(condition.shape, generator=latent_rng)
                    endpoint = integrate(
                        teacher,
                        noise.to(device),
                        condition,
                        args.flow_steps,
                    )
                    if not endpoint.isfinite().all().item():
                        raise FloatingPointError(f"Nonfinite teacher endpoint at row {block.start}.")
                    noises[block, draw] = noise.numpy()
                    endpoints[block, draw] = endpoint.cpu().numpy()
        for array in (conditions, noises, endpoints):
            array.flush()
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        directory.rename(args.output)
    print(f"Cached {condition_count * args.draws} teacher pairs in {args.output}.", flush=True)


class TeacherPairs:
    """Memory-map a completed teacher cache and sample jointly indexed triplets."""

    def __init__(self, directory: Path) -> None:
        """Validate the manifest and float32 latent-array shapes before sampling."""
        self.manifest = json.loads((directory / "manifest.json").read_text())
        if self.manifest.get("version") != 1:
            raise ValueError(f"Expected a version 1 teacher cache in {directory}.")
        self.draws: int = self.manifest["draws"]
        condition_count = self.manifest["trajectory_count"] * len(self.manifest["factors"])
        token_shape = tuple(self.manifest["token_shape"])
        self.size = condition_count * self.draws
        if self.size < 1 or len(token_shape) != 2 or min(token_shape) < 1:
            raise ValueError(f"Invalid teacher cache dimensions in {directory}.")
        pair_shape = (condition_count, self.draws, *token_shape)
        self.conditions = self._open(directory / "condition.npy", (condition_count, *token_shape))
        self.noises = self._open(directory / "noise.npy", pair_shape)
        self.endpoints = self._open(directory / "endpoint.npy", pair_shape)

    @staticmethod
    def _open(path: Path, shape: tuple[int, ...]) -> np.ndarray:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.dtype != np.float32 or array.shape != shape:
            raise ValueError(f"Expected {path.name} float32 {shape}, got {array.dtype} {array.shape}.")
        return array

    def sample(
        self,
        batch_size: int,
        generator: torch.Generator,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Sample paired triplets uniformly with replacement.

        Args:
            batch_size: Number of paired examples.
            generator: Seeded CPU random generator.
            device: Device for model inputs.

        Returns:
            Noise, condition and teacher target, each float32 [B,L,D].
        """
        indices = torch.randint(self.size, (batch_size,), generator=generator).numpy()
        rows, draws = np.divmod(indices, self.draws)
        return (
            torch.from_numpy(self.noises[rows, draws]).to(device),
            torch.from_numpy(self.conditions[rows]).to(device),
            torch.from_numpy(self.endpoints[rows, draws]).to(device),
        )
