"""Coordinate and finite-difference Burgers residuals in normalized (t,x)."""

import torch
from torch import Tensor
from torch.nn import functional as F

from .models.coordinate import FieldDecoder


def coordinates(field: Tensor) -> Tensor:
    """Return a row-major [T*X,2] grid on [0,1]² for fields [B,1,T,X]."""
    axes = [
        torch.linspace(
            0,
            1,
            n,
            device=field.device,
            dtype=field.dtype,
        )
        for n in field.shape[-2:]
    ]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 2)


@torch.enable_grad()
def derivatives(
    decoder: FieldDecoder,
    latent: Tensor,
    coords: Tensor,
    training: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Evaluate a scalar field and its coordinate derivatives.

    Args:
        decoder: Pointwise coordinate decoder.
        latent: Float latent tokens [B,L,D].
        coords: Query coordinates [Q,2], ordered time then space.
        training: Retain the second derivative graph for parameter gradients.

    Returns:
        Values [B,Q], first derivatives [B,Q,2] and spatial curvature [B,Q].
    """
    points = coords.detach().expand(latent.shape[0], -1, -1).clone().requires_grad_()
    values = decoder(latent, points)
    # Each output depends only on its own point. Summation selects the diagonal
    # of the coordinate Jacobian without materializing a [B,Q,B,Q,2] tensor.
    jacobian = torch.autograd.grad(values.sum(), points, create_graph=True)[0]
    curvature = torch.autograd.grad(jacobian[..., 1].sum(), points, create_graph=training)[0][
        ..., 1
    ]
    return values, jacobian, curvature


def coordinate_residual(values: Tensor, jacobian: Tensor, curvature: Tensor) -> Tensor:
    """Return residuals [B,Q] given u, (u_t,u_x), and u_xx."""
    return jacobian[..., 0] + values * jacobian[..., 1] - 0.001 * curvature


def grid_residual(field: Tensor) -> Tensor:
    """Central differences on [B,1,T,X], with periodic space and replicated time."""
    dt = 1 / (field.size(-2) - 1)
    dx = 1 / (field.size(-1) - 1)
    time = F.pad(field, (0, 0, 1, 1), mode="replicate")
    left, right = field.roll(1, -1), field.roll(-1, -1)
    return (
        (time[:, :, 2:] - time[:, :, :-2]) / (2 * dt)
        + field * (right - left) / (2 * dx)
        - 0.001 * (right - 2 * field + left) / dx**2
    )
