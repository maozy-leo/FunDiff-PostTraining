"""Partial DiT updates, low-rank adapters and truncated Euler trajectories."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from fundiff.models.coordinate import DiT


class LowRankLinear(nn.Module):
    """Frozen linear map plus (alpha / rank) * up @ down, initially zero."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
    ) -> None:
        """Attach a rank-sized update to the supplied pretrained linear layer.

        Args:
            base: Original dense layer to freeze.
            rank: Number of adapter dimensions.
            alpha: Positive multiplier in the effective update scale alpha / rank.
        """
        super().__init__()
        if not 1 <= rank <= min(base.weight.shape):
            raise ValueError(f"Expected rank in [1, {min(base.weight.shape)}], got {rank}.")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError(f"Expected finite positive alpha, got {alpha}.")

        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.down = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.up = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def increment(self) -> Tensor:
        """Return the differentiable effective weight change [out_features, in_features]."""
        return self.scale * (self.up @ self.down)

    def forward(self, inputs: Tensor) -> Tensor:
        """Map floating inputs [..., in_features] to outputs [..., out_features]."""
        update = F.linear(F.linear(inputs, self.down), self.up)
        return self.base(inputs) + self.scale * update


class Adaptation:
    """Manage trainable DiT parameters and export native weights for sampling."""

    def __init__(
        self,
        model: DiT,
        method: str,
        scope: str,
        rank: int,
        alpha: float,
    ) -> None:
        """Configure one partial update or install three zero-initialized adapters.

        Args:
            model: Pretrained native velocity network; modified in place.
            method: 'partial' for selected full weights or 'lora' for adapters.
            scope: 'head', 'block-head' or 'matched'; LoRA uses matched layers.
            rank: Inner dimension of each LoRA update.
            alpha: Numerator of each LoRA update's scale.
        """
        self.model = model.requires_grad_(False)
        self.adapters: dict[str, LowRankLinear] = {}
        last_block = len(model.blocks) - 1
        matched_names = (
            f"blocks.{last_block}.mlp.0",
            f"blocks.{last_block}.mlp.2",
            "output.1",
        )
        if method == "lora" and scope == "matched":
            for name in matched_names:
                adapter = LowRankLinear(model.get_submodule(name), rank, alpha)
                model.set_submodule(name, adapter)
                self.adapters[name] = adapter
        elif method == "partial" and scope == "matched":
            for name in matched_names:
                model.get_submodule(name).weight.requires_grad_(True)
        elif method == "partial" and scope in {"head", "block-head"}:
            model.output.requires_grad_(True)
            if scope == "block-head":
                model.blocks[-1].requires_grad_(True)
        else:
            raise ValueError(f"Unsupported adaptation method {method!r} and scope {scope!r}.")

        self.trainable = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        self.reference = {}
        if not self.adapters:
            self.reference = {
                name: value.detach().clone() for name, value in self.trainable.items()
            }

    def weight_penalty(self) -> Tensor:
        """Return the scalar sum of squared displacements from pretrained weights."""
        if self.adapters:
            differences = (adapter.increment() for adapter in self.adapters.values())
        else:
            differences = (
                parameter - self.reference[name] for name, parameter in self.trainable.items()
            )
        return torch.stack([difference.square().sum() for difference in differences]).sum()

    @torch.no_grad()
    def merged_state(self) -> dict[str, Tensor]:
        """Return a native DiT state dict with adapters folded into linear weights."""
        state = dict(self.model.state_dict())
        for name, adapter in self.adapters.items():
            for key in adapter.state_dict():
                del state[f"{name}.{key}"]
            state[f"{name}.weight"] = adapter.base.weight + adapter.increment()
            if adapter.base.bias is not None:
                state[f"{name}.bias"] = adapter.base.bias.detach()
        return state

    @torch.no_grad()
    def restore(self, values: dict[str, Tensor]) -> None:
        """Restore the post-training tensors into an already configured base model.

        Args:
            values: Original parameter names and tensors of matching shapes.
                For LoRA these are the unmerged down/up factors.
        """
        if values.keys() != self.trainable.keys():
            raise ValueError("Trainable parameter names differ from the saved adaptation.")
        for name, parameter in self.trainable.items():
            if parameter.shape != values[name].shape:
                raise ValueError(
                    f"Expected saved {name} shape {parameter.shape}, got {values[name].shape}."
                )
            parameter.copy_(values[name])


def truncated_euler(
    model: nn.Module,
    noise: Tensor,
    condition: Tensor,
    steps: int,
    backprop_steps: int,
) -> Tensor:
    """Integrate the full current velocity field, differentiating its final suffix.

    Args:
        model: Conditional velocity network with shared parameters at every step.
        noise: Initial Gaussian floats [batch, slots, width].
        condition: Frozen FAE condition, same shape and dtype as noise.
        steps: Total number of Euler evaluations over [0, 1].
        backprop_steps: Number of final evaluations retained in the graph.

    Returns:
        Endpoint with the shape of noise and gradients to the trainable suffix.
    """
    if not 1 <= backprop_steps <= steps:
        raise ValueError(f"Expected 1 <= backprop_steps <= steps, got {backprop_steps}, {steps}.")
    if noise.ndim != 3 or condition.shape != noise.shape:
        raise ValueError(
            f"Expected paired [B,L,D] noise and condition, got {noise.shape}, {condition.shape}."
        )

    state = noise.detach()
    for index in range(steps):
        with torch.set_grad_enabled(index >= steps - backprop_steps):
            time = state.new_full((len(state),), index / steps)
            state = state + model(state, time, condition) / steps
    return state
