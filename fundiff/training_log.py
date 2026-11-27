"""Console and file logging for training runs."""

import logging
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

GIBIBYTE = 1024**3


@contextmanager
def training_logger(path: Path, rank: int) -> Iterator[logging.Logger]:
    """Write training events to stdout and append them to a per-checkpoint log.

    Args:
        path: Log file alongside the checkpoint.
        rank: Process rank. Only rank zero writes to the shared log.

    Yields:
        A logger scoped to the run, disabled on other ranks.
    """
    logger = logging.Logger(__name__, level=logging.INFO)
    logger.disabled = rank != 0
    if logger.disabled:
        yield logger
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    with path.open("a", encoding="utf-8") as log_file:
        for stream in (sys.stdout, log_file):
            handler = logging.StreamHandler(stream)
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        try:
            logger.info("Training log path=%s", path)
            yield logger
        except KeyboardInterrupt:
            logger.warning("Training interrupted")
            raise
        except Exception:
            logger.exception("Training failed")
            raise


def describe_device(device: torch.device) -> str:
    """Describe the selected training device and the PyTorch runtime.

    Args:
        device: Device assigned to the process.

    Returns:
        Device details for the startup log.
    """
    description = f"device={device} torch={torch.__version__}"
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        cuda_version = torch.version.cuda
        runtime = f"cuda={cuda_version}" if cuda_version else f"hip={torch.version.hip}"
        return (
            f'{description} {runtime} gpu="{properties.name}" '
            f"gpu_total_gib={properties.total_memory / GIBIBYTE:.2f}"
        )
    if device.type == "cpu":
        return f"{description} cpu_threads={torch.get_num_threads()}"
    return description


def read_gpu_activity(gpu_id: str) -> str:
    """Sample activity for a GPU by UUID so CUDA device remapping is respected.

    Args:
        gpu_id: NVIDIA GPU or MIG UUID accepted by nvidia-smi.

    Returns:
        A log suffix with utilization and temperature, or an empty suffix
        if nvidia-smi is unavailable or the query fails.
    """
    command = [
        "nvidia-smi",
        "-i",
        gpu_id,
        "--query-gpu=utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        sample = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=1,
        )
    except (OSError, subprocess.SubprocessError):
        return ""

    utilization, separator, temperature = sample.stdout.strip().partition(",")
    if not separator:
        return ""
    return f" gpu_util_pct={utilization.strip()} gpu_temp_c={temperature.strip()}"


class TrainingProgress:
    """Track throughput and wall-clock time for the current training session."""

    def __init__(
        self,
        device: torch.device,
        start_step: int,
        total_steps: int,
        global_batch_size: int,
    ) -> None:
        """Start timing when the model and data are ready to train.

        Args:
            device: Training device of rank zero.
            start_step: Number of optimizer steps already completed.
            total_steps: Target number of completed optimizer steps.
            global_batch_size: Number of samples processed per step across ranks.
        """
        self.device = device
        self.start_step = start_step
        self.total_steps = total_steps
        self.global_batch_size = global_batch_size
        self.started_at = perf_counter()
        self.last_report_at = self.started_at
        self.last_report_step = start_step
        self.gpu_id: str | None = None
        if device.type == "cuda" and torch.version.cuda:
            properties = torch.cuda.get_device_properties(device)
            device_uuid = getattr(properties, "uuid", None)
            if device_uuid is not None:
                self.gpu_id = str(device_uuid)
                if not self.gpu_id.startswith(("GPU-", "MIG-")):
                    self.gpu_id = f"GPU-{self.gpu_id}"

    def report(
        self,
        logger: logging.Logger,
        step: int,
        epoch: int,
        loss: Tensor,
        learning_rate: float,
    ) -> None:
        """Log the latest optimizer step and timing estimates.

        Args:
            logger: Logger for the current training run.
            step: Number of completed optimizer steps.
            epoch: One-based epoch containing the step.
            loss: Detached scalar floating-point tensor, averaged across ranks.
            learning_rate: Learning rate used for the completed step.
        """
        loss_value = loss.item()
        now = perf_counter()
        elapsed = now - self.started_at
        interval = max(now - self.last_report_at, 1e-9)
        throughput = (step - self.last_report_step) * self.global_batch_size / interval
        eta = elapsed / (step - self.start_step) * (self.total_steps - step)

        logger.info(
            "step=%d/%d epoch=%d loss=%.6g lr=%.4g samples_per_s=%.1f "
            "elapsed=%s eta=%s%s",
            step,
            self.total_steps,
            epoch,
            loss_value,
            learning_rate,
            throughput,
            timedelta(seconds=round(elapsed)),
            timedelta(seconds=round(eta)),
            self._device_status(),
        )
        self.last_report_at = now
        self.last_report_step = step

    def _device_status(self) -> str:
        """Return process and device-wide GPU memory in GiB when available."""
        if self.device.type != "cuda":
            return ""

        try:
            free, total = torch.cuda.mem_get_info(self.device)
            allocated = torch.cuda.memory_allocated(self.device)
            reserved = torch.cuda.memory_reserved(self.device)
        except RuntimeError:
            return " gpu_memory=unavailable"

        activity = read_gpu_activity(self.gpu_id) if self.gpu_id else ""
        return (
            f" gpu_used_gib={(total - free) / GIBIBYTE:.2f}/{total / GIBIBYTE:.2f}"
            f" torch_allocated_gib={allocated / GIBIBYTE:.2f}"
            f" torch_reserved_gib={reserved / GIBIBYTE:.2f}{activity}"
        )
