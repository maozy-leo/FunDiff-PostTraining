"""Latent rectified flow and discrete grid diffusion for Burgers reconstruction."""

import torch
from torch import Tensor, nn

from .physics import grid_residual


def flow_pair(target: Tensor, noise: Tensor, time: Tensor) -> tuple[Tensor, Tensor]:
    """Interpolate [B,L,D] endpoints at [B] times; return position and velocity."""
    return time[:, None, None] * target + (1 - time[:, None, None]) * noise, target - noise


@torch.no_grad()
def integrate(
    model: nn.Module,
    noise: Tensor,
    condition: Tensor,
    steps: int = 100,
) -> Tensor:
    """Euler-integrate conditional velocity from Gaussian noise to [B,L,D] tokens."""
    if steps < 1:
        raise ValueError(f"Expected positive flow steps, got {steps}.")
    state = noise
    for index in range(steps):
        time = state.new_full((len(state),), index / steps)
        state = state + model(state, time, condition) / steps
    return state


class GridDiffusion(nn.Module):
    """DDPM noise schedule, DDIM transitions and normalized DPS guidance."""

    def __init__(self, steps: int = 1000, schedule: str = "linear") -> None:
        super().__init__()
        if steps < 2:
            raise ValueError("Grid diffusion needs at least two noise levels.")
        times = torch.linspace(0, 1, steps + 1)
        if schedule == "linear":
            betas = torch.linspace(1e-4, 0.02, steps)
        elif schedule in {"cosine", "sigmoid"}:
            if schedule == "cosine":
                cumulative = torch.cos((times + 0.008) / 1.008 * torch.pi / 2).square()
            else:
                cumulative = torch.sigmoid(times.new_tensor(3)) - torch.sigmoid(times * 6 - 3)
            betas = (1 - cumulative[1:] / cumulative[:-1]).clamp(
                1e-5 if schedule == "sigmoid" else 0, 0.999
            )
        else:
            raise ValueError(f"Unknown schedule {schedule!r}.")
        self.register_buffer("betas", betas)
        self.register_buffer("alpha_bar", (1 - betas).cumprod(0))

    def corrupt(
        self,
        field: Tensor,
        time: Tensor,
        noise: Tensor,
    ) -> Tensor:
        """Return noisy [B,1,T,X] samples at integer noise levels [B]."""
        alpha = self.alpha_bar[time].reshape(
            -1,
            1,
            1,
            1,
        )
        return alpha.sqrt() * field + (1 - alpha).sqrt() * noise

    @staticmethod
    def guidance(
        clean: Tensor,
        observed: Tensor,
        observation_weight: float,
        pde_weight: float,
    ) -> Tensor:
        """Combine globally normalized observation and finite-difference PDE gradients."""
        gradient = 2 * (clean - observed) / clean.numel()
        result = observation_weight * gradient / (gradient.norm() + 1e-8)
        if pde_weight:
            with torch.enable_grad():
                point = clean.detach().requires_grad_()
                gradient = torch.autograd.grad(grid_residual(point).square().mean(), point)[0]
            result = result + pde_weight * gradient / (gradient.norm() + 1e-8)
        return result

    def reverse_step(
        self,
        state: Tensor,
        epsilon: Tensor,
        time: int,
        next_time: int | None,
        noise: Tensor,
        observation: Tensor | None = None,
        observation_weight: float = 0,
        pde_weight: float = 0,
    ) -> Tensor:
        """Take one stochastic DDPM (next_time=None) or deterministic DDIM step."""
        alpha = self.alpha_bar[time]
        clean = (state - (1 - alpha).sqrt() * epsilon) / alpha.sqrt()
        correction = (
            self.guidance(
                clean,
                observation,
                observation_weight,
                pde_weight,
            )
            if observation is not None
            else 0.0
        )
        if next_time is not None:
            next_alpha = self.alpha_bar[next_time]
            return next_alpha.sqrt() * (clean - correction) + (1 - next_alpha).sqrt() * epsilon
        beta = self.betas[time]
        mean = (state - beta * epsilon / (1 - alpha).sqrt()) / (1 - beta).sqrt()
        return mean - beta * correction / alpha.sqrt() + (time > 0) * beta.sqrt() * noise

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        noise: Tensor,
        observed: Tensor,
        method: str,
        steps: int,
        observation_weight: float,
        pde_weight: float,
    ) -> Tensor:
        """Reconstruct [B,1,T,X] from a resized observation using DDPM or DDIM."""
        total = len(self.betas)
        if method == "ddpm":
            pairs = [(index, None) for index in reversed(range(total))]
        elif method == "ddim" and 1 <= steps <= total:
            # JAX clamps index T to T-1 when looking up the alpha table; its
            # denoiser receives the original t=T for that first DDIM step.
            times = torch.linspace(total, 0, steps + 1).round().long().tolist()
            pairs = list(zip(times, times[1:]))
        else:
            raise ValueError(
                f"Invalid grid sampling method or number of steps: {method}, {steps}."
            )
        state = noise
        context = observed if model.conditional else None
        for index, next_time in pairs:
            time = noise.new_full((len(state),), index)
            epsilon = model(state, time, context)
            early = index >= 0.8 * total
            gradient_weight = (
                observation_weight / 10 if pde_weight and early else observation_weight
            )
            state = self.reverse_step(
                state,
                epsilon,
                min(index, total - 1),
                next_time,
                torch.randn_like(state) if next_time is None else torch.zeros_like(state),
                observed if observation_weight or pde_weight else None,
                gradient_weight,
                pde_weight if early else 0,
            )
        return state
