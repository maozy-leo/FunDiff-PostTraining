"""Grid operator baselines AViT and DPOT for scalar [B,1,T,X] fields."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .coordinate import gelu


class AxialBlock(nn.Module):
    """Preserve the axis order of the published Burgers AViT einsums."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width, eps=1e-6, bias=False)
        self.project = nn.Linear(width, width * 7)
        self.qnorm = nn.LayerNorm(width // heads, eps=1e-6, bias=False)
        self.knorm = nn.LayerNorm(width // heads, eps=1e-6, bias=False)
        self.attention_output = nn.Linear(width, width)
        self.mlp_output = nn.Linear(width * 4, width)
        self.gamma = nn.Parameter(torch.full((width,), 1e-6))

    def forward(self, field: Tensor) -> Tensor:
        """Update channels-last patch tokens [B,H,W,D]."""
        width = field.shape[-1]
        q, k, v, mlp = self.project(self.norm(field)).split(
            (width, width, width, 4 * width), dim=-1
        )
        q = self.qnorm(q.unflatten(-1, (self.heads, -1)))
        k = self.knorm(k.unflatten(-1, (self.heads, -1)))
        v = v.unflatten(-1, (self.heads, -1))
        # After the reference transpose, q/k contract over heads at each grid point
        # independently. Both spatial passes therefore give the same result.
        weights = ((q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])).softmax(-1)
        attended = 2 * (weights @ v).flatten(-2)
        return field + self.gamma * (
            self.attention_output(attended) + self.mlp_output(F.gelu(mlp, approximate="tanh"))
        )


class AViT(nn.Module):
    """Hierarchical patch stem, axial processor and transposed-convolution readout."""

    def __init__(
        self,
        side: int = 256,
        width: int = 512,
        depth: int = 8,
        heads: int = 8,
    ) -> None:
        super().__init__()
        low = width // 4
        self.position = nn.Parameter(torch.randn(side // 16, side // 16, width) * 0.02)
        self.stem = nn.Sequential(
            nn.Conv2d(
                1,
                low,
                4,
                stride=4,
                bias=False,
            ),
            nn.GroupNorm(8, low, eps=1e-6),
            gelu(),
            nn.Conv2d(
                low,
                low,
                2,
                stride=2,
                bias=False,
            ),
            nn.GroupNorm(8, low, eps=1e-6),
            gelu(),
            nn.Conv2d(
                low,
                width,
                2,
                stride=2,
                bias=False,
            ),
            nn.GroupNorm(8, width, eps=1e-6),
        )
        self.blocks = nn.Sequential(*(AxialBlock(width, heads) for _ in range(depth)))
        self.output = nn.Sequential(
            nn.ConvTranspose2d(
                width,
                low,
                2,
                stride=2,
                bias=False,
            ),
            nn.GroupNorm(8, low, eps=1e-6),
            gelu(),
            nn.ConvTranspose2d(
                low,
                low,
                2,
                stride=2,
                bias=False,
            ),
            nn.GroupNorm(8, low, eps=1e-6),
            gelu(),
            nn.ConvTranspose2d(
                low,
                1,
                4,
                stride=4,
                bias=False,
            ),
        )

    def forward(self, field: Tensor) -> Tensor:
        """Map float32 fields [B,1,T,X] through axial patch features back to the same grid."""
        patches = self.stem(field).movedim(1, -1) + self.position
        return self.output(self.blocks(patches).movedim(-1, 1))


class FourierMixer(nn.Module):
    """Block-diagonal complex MLP over the retained 2-D Fourier coefficients."""

    def __init__(
        self,
        width: int,
        blocks: int,
        modes: int,
    ) -> None:
        super().__init__()
        self.blocks = blocks
        self.modes = modes
        block = width // blocks
        scale = 1 / block**2
        self.w1 = nn.Parameter(
            torch.rand(
                2,
                blocks,
                block,
                block,
            )
            * scale
        )
        self.b1 = nn.Parameter(torch.rand(2, blocks, block) * scale)
        self.w2 = nn.Parameter(torch.rand_like(self.w1) * scale)
        self.b2 = nn.Parameter(torch.rand_like(self.b1) * scale)

    def forward(self, field: Tensor) -> Tensor:
        """Transform real features [B,C,T,X] in Fourier space and restore their grid."""
        spectrum = torch.fft.rfft2(field, norm="ortho").movedim(1, -1)
        grouped = spectrum.unflatten(-1, (self.blocks, -1))
        kept = grouped[:, : self.modes, : self.modes]
        hidden = torch.einsum(
            "...bi,bio->...bo", kept, torch.complex(*self.w1)
        ) + torch.complex(*self.b1)
        hidden = torch.complex(
            F.gelu(hidden.real, approximate="tanh"), F.gelu(hidden.imag, approximate="tanh")
        )
        result = torch.einsum(
            "...bi,bio->...bo", hidden, torch.complex(*self.w2)
        ) + torch.complex(*self.b2)
        filtered = torch.zeros_like(grouped)
        filtered[:, : self.modes, : self.modes] = result
        return field + torch.fft.irfft2(
            filtered.flatten(-2).movedim(-1, 1), s=field.shape[-2:], norm="ortho"
        )


class OperatorBlock(nn.Module):
    """Residual Fourier mixing and a pointwise channel MLP."""

    def __init__(self, width: int, modes: int) -> None:
        super().__init__()
        self.mix = nn.Sequential(
            nn.GroupNorm(8, width, eps=1e-6), FourierMixer(width, 4, modes)
        )
        self.mlp = nn.Sequential(
            nn.GroupNorm(8, width, eps=1e-6),
            nn.Conv2d(width, 2 * width, 1),
            gelu(),
            nn.Conv2d(2 * width, width, 1),
        )

    def forward(self, field: Tensor) -> Tensor:
        """Mix modes and channels while preserving the input [B,C,T,X] feature shape."""
        return field + self.mlp(self.mix(field))


class DPOT(nn.Module):
    """Adaptive Fourier operator with a learned patch embedding and spatial readout."""

    def __init__(
        self,
        side: int = 256,
        width: int = 512,
        depth: int = 8,
        patch: int = 16,
    ) -> None:
        super().__init__()
        self.position = nn.Parameter(
            torch.empty(
                1,
                side // patch,
                side // patch,
                width,
            )
        )
        nn.init.trunc_normal_(
            self.position,
            std=0.02,
            a=-0.04,
            b=0.04,
        )
        self.stem = nn.Sequential(
            nn.Conv2d(
                3,
                width,
                patch,
                stride=patch,
            ),
            gelu(),
            nn.Conv2d(width, width, 1),
        )
        self.blocks = nn.Sequential(*(OperatorBlock(width, 32) for _ in range(depth)))
        self.output = nn.Sequential(
            nn.ConvTranspose2d(
                width,
                32,
                patch,
                stride=patch,
            ),
            gelu(),
            nn.Conv2d(32, 32, 1),
            gelu(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, field: Tensor) -> Tensor:
        """Append physical coordinates to float32 fields [B,1,T,X] and reconstruct the grid."""
        height, width = field.shape[-2:]
        axes = [
            torch.linspace(
                0,
                1,
                n,
                device=field.device,
                dtype=field.dtype,
            )
            for n in (height, width)
        ]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij")).expand(
            field.shape[0],
            -1,
            -1,
            -1,
        )
        patches = self.stem(torch.cat((field, grid), dim=1)) + self.position.movedim(-1, 1)
        return self.output(self.blocks(patches))
