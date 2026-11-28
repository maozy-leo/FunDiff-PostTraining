"""Regression tests for endpoint physics and truncated DiT gradients."""

import torch
from torch import Tensor

from common import physics_loss
from finetune.adaptation import Adaptation, truncated_euler
from fundiff.models.coordinate import DiT, FieldDecoder, TanhGELU
from fundiff.models.factory import ModelSpec
from fundiff.physics import coordinate_residual, derivatives
from fundiff.sampling import integrate


def test_chunked_endpoint_gradient_matches_full_graph() -> None:
    """An uneven final query chunk must preserve both the mean and its derivative."""
    torch.manual_seed(42)
    decoder = FieldDecoder(
        ModelSpec("fae", "smoke").field_config(),
        activation=TanhGELU,
    ).double().requires_grad_(False)
    # Two independent endpoints, each with four latent tokens of width eight.
    endpoint = torch.randn((2, 4, 8), dtype=torch.float64).requires_grad_()
    coords = torch.rand(7, 2, dtype=torch.float64)
    actual = physics_loss(
        decoder,
        endpoint,
        coords,
        chunk=3,
    )
    values, jacobian, curvature = derivatives(
        decoder,
        endpoint,
        coords,
        training=True,
    )
    expected = coordinate_residual(values, jacobian, curvature).square().mean()

    actual_gradient = torch.autograd.grad(actual, endpoint)[0]
    expected_gradient = torch.autograd.grad(expected, endpoint)[0]
    assert expected_gradient.norm().item() > 0
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_gradient, expected_gradient)


def test_truncation_changes_only_the_gradient() -> None:
    """Compare exact full/suffix derivatives of a scalar velocity at fixed noise."""
    class LinearVelocity(torch.nn.Module):
        """Multiply state [B,L,D] by a shared scalar at every Euler step."""

        def __init__(self) -> None:
            super().__init__()
            self.rate = torch.nn.Parameter(torch.tensor(0.6))

        def forward(
            self,
            state: Tensor,
            time: Tensor,
            condition: Tensor,
        ) -> Tensor:
            """Return velocity with the input state's [B,L,D] shape."""
            return self.rate * state

    model = LinearVelocity()
    noise = torch.ones(1, 1, 1)
    steps = 3
    reference = integrate(
        model,
        noise,
        noise,
        steps,
    )
    for retained in (1, 2, 3):
        endpoint = truncated_euler(
            model,
            noise,
            noise,
            steps,
            retained,
        )
        gradient = torch.autograd.grad(endpoint.sum(), model.rate)[0]
        expected = retained / steps * (1 + model.rate.detach() / steps) ** (steps - 1)
        torch.testing.assert_close(endpoint, reference)
        torch.testing.assert_close(gradient, expected)


def test_lora_merge_and_effective_weight_penalty() -> None:
    """Zero adapters preserve the teacher, and merged weights preserve a trained adapter."""
    torch.manual_seed(12)
    config = ModelSpec("dit", "smoke").field_config()
    model = DiT(config)
    # [batch, slots, width] for the smoke DiT.
    noise = torch.randn(2, 4, 8)
    time = torch.rand(2)
    teacher_velocity = model(noise, time, noise).detach()
    adapted = Adaptation(
        model,
        "lora",
        "matched",
        rank=2,
        alpha=4,
    )
    torch.testing.assert_close(model(noise, time, noise), teacher_velocity)
    assert adapted.weight_penalty().item() == 0

    output_adapter = adapted.adapters["output.1"]
    with torch.no_grad():
        output_adapter.up.normal_()
    merged = DiT(config)
    merged.load_state_dict(adapted.merged_state())
    effective_delta = merged.output[1].weight - output_adapter.base.weight
    torch.testing.assert_close(adapted.weight_penalty(), effective_delta.square().sum())
    torch.testing.assert_close(merged(noise, time, noise), model(noise, time, noise))
