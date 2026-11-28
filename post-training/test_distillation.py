"""Verify cached teacher pairs and continuation of an actual one-step student."""

from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat

from common import load_pair
from distill.cache import generate_cache
from distill.training import train_student
from fundiff.checkpoints import fingerprint, read_checkpoint, save_atomic
from fundiff.models.factory import ModelSpec, build_model
from fundiff.sampling import integrate


def test_teacher_pairs_and_student_resume(tmp_path: Path) -> None:
    """Reintegrate every cached label and compare resumed and uninterrupted students.

    Args:
        tmp_path: Isolated pytest directory for native smoke models and a tiny MAT.
    """
    torch.manual_seed(19)
    fae_path = tmp_path / "fae.pt"
    teacher_path = tmp_path / "teacher.pt"
    mat_path = tmp_path / "burgers.mat"
    # [trajectory, physical time including the final snapshot, spatial point].
    fields = np.random.default_rng(19).normal(size=(3, 21, 20)).astype(np.float32)
    savemat(mat_path, {"output": fields})
    for method, path in (("fae", fae_path), ("dit", teacher_path)):
        spec = ModelSpec(method, "smoke")
        payload = {
            "format": 1,
            "spec": asdict(spec),
            "run": {"split": 2},
            "model": build_model(spec).state_dict(),
            "fae_hash": fingerprint(fae_path) if method == "dit" else None,
        }
        save_atomic(payload, path)

    cache = tmp_path / "pairs"
    generate_cache(Namespace(
        dit=teacher_path,
        fae=fae_path,
        data=mat_path,
        output=cache,
        factors=[1],
        samples=2,
        draws=2,
        batch_size=2,
        flow_steps=3,
        noise_level=0.0,
        seed=25,
        device="cpu",
    ))
    teacher, _, _ = load_pair(teacher_path, fae_path, torch.device("cpu"))
    conditions = torch.from_numpy(np.load(cache / "condition.npy"))  # [C,L,D]
    noises = torch.from_numpy(np.load(cache / "noise.npy"))  # [C,J,L,D]
    endpoints = torch.from_numpy(np.load(cache / "endpoint.npy"))  # [C,J,L,D]
    assert not torch.equal(noises[:, 0], noises[:, 1])
    for draw in range(noises.size(1)):
        expected = integrate(
            teacher,
            noises[:, draw],
            conditions,
            3,
        )
        torch.testing.assert_close(endpoints[:, draw], expected)

    pure = tmp_path / "pure.pt"
    options = Namespace(
        cache=cache,
        dit=teacher_path,
        fae=fae_path,
        output=pure,
        steps=1,
        lr=0.001,
        batch_size=2,
        pde_weight=0.0,
        warmup_steps=2,
        queries=3,
        chunk=2,
        save_every=1,
        log_every=1,
        seed=42,
        device="cpu",
        resume=None,
        init_from=None,
    )
    train_student(options)
    options.pde_weight = 0.01
    options.init_from = pure
    options.output = tmp_path / "resumed.pt"
    train_student(options)
    options.steps = 2
    options.resume, options.init_from = options.output, None
    train_student(options)
    resumed = read_checkpoint(options.output)
    options.output = tmp_path / "uninterrupted.pt"
    options.resume, options.init_from = None, pure
    train_student(options)
    uninterrupted = read_checkpoint(options.output)

    assert resumed["step"] == uninterrupted["step"] == 3
    for name, tensor in uninterrupted["model"].items():
        assert torch.equal(resumed["model"][name], tensor), name
