"""Deterministic Burgers baselines. All public models accept and return [B,1,T,X]."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .coordinate import FieldConfig, FieldEncoder, gelu


class SpectralLayer(nn.Module):
    """Mix positive and negative temporal frequencies on a real 2-D Fourier grid."""

    def __init__(self, width: int, modes: int) -> None:
        super().__init__()
        self.modes = modes
        shape = (2, width, width, modes, modes)
        self.positive = nn.Parameter(torch.randn(shape) / width**2)
        self.negative = nn.Parameter(torch.randn(shape) / width**2)
        self.local = nn.Conv2d(width, width, 1)

    def forward(self, field: Tensor) -> Tensor:
        """Return spectrally mixed features [B,C,T,X] with a local residual."""
        freq = torch.fft.rfft2(field)
        modes = self.modes
        if modes > min(field.shape[-2] // 2, freq.shape[-1]):
            raise ValueError(f"Too many Fourier modes ({modes}) for grid {field.shape[-2:]}.")
        out = torch.zeros_like(freq)
        for band, kernel in (
            (slice(0, modes), self.positive),
            (slice(-modes, None), self.negative),
        ):
            out[:, :, band, :modes] = torch.einsum(
                "bcij,coij->boij", freq[:, :, band, :modes], torch.complex(*kernel)
            )
        return F.gelu(
            torch.fft.irfft2(out, s=field.shape[-2:]) + self.local(field), approximate="tanh"
        )


class FNO(nn.Module):
    """Fourier neural operator for scalar Burgers fields."""

    def __init__(
        self,
        width: int = 32,
        modes: int = 32,
        depth: int = 4,
    ) -> None:
        super().__init__()
        self.lift = nn.Linear(1, width)
        self.layers = nn.Sequential(*(SpectralLayer(width, modes) for _ in range(depth)))
        self.readout = nn.Sequential(nn.Linear(width, width), gelu(), nn.Linear(width, 1))

    def forward(self, field: Tensor) -> Tensor:
        """Lift float32 fields [B,1,T,X] into Fourier features and return predictions [B,1,T,X]."""
        tokens = self.lift(field.movedim(1, -1)).movedim(-1, 1)
        return self.readout(self.layers(tokens).movedim(1, -1)).movedim(-1, 1)


class ViT(nn.Module):
    """Direct patch-to-patch transformer regression."""

    def __init__(self, config: FieldConfig) -> None:
        super().__init__()
        self.encoder = FieldEncoder(config, use_slots=False)
        self.patch = config.patch
        self.readout = nn.Linear(config.width, self.patch**2)

    def forward(self, field: Tensor) -> Tensor:
        """Predict output patches and fold them back onto the input grid [B,1,T,X]."""
        batch, _, height, width = field.shape
        patches = self.readout(self.encoder(field))
        patches = patches.reshape(
            batch,
            height // self.patch,
            width // self.patch,
            self.patch,
            self.patch,
        )
        return patches.transpose(2, 3).reshape(
            batch,
            1,
            height,
            width,
        )


class PeriodicBlock(nn.Sequential):
    """Two circular convolutions with one-group normalization."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__(
            nn.Conv2d(
                inputs,
                outputs,
                3,
                padding=1,
                padding_mode="circular",
            ),
            nn.GroupNorm(1, outputs, eps=1e-6),
            gelu(),
            nn.Conv2d(
                outputs,
                outputs,
                3,
                padding=1,
                padding_mode="circular",
            ),
            nn.GroupNorm(1, outputs, eps=1e-6),
            gelu(),
        )


class UNet(nn.Module):
    """Four-scale periodic convolutional U-Net."""

    def __init__(self, width: int = 32) -> None:
        super().__init__()
        channels = [width * 2**stage for stage in range(5)]
        self.stem = PeriodicBlock(1, width)
        self.down = nn.ModuleList(PeriodicBlock(a, b) for a, b in zip(channels, channels[1:]))
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(
                b,
                a,
                2,
                stride=2,
            )
            for a, b in zip(channels, channels[1:])
        )
        self.fuse = nn.ModuleList(PeriodicBlock(2 * a, a) for a in channels[:-1])
        self.output = nn.Conv2d(
            width,
            1,
            3,
            padding=1,
            padding_mode="circular",
        )

    def forward(self, field: Tensor) -> Tensor:
        """Reconstruct float32 grids [B,1,T,X] through periodic multiscale features."""
        features = self.stem(field)
        skips = []
        for block in self.down:
            skips.append(features)
            features = F.max_pool2d(block(features), 2)
        for up, fuse, skip in zip(reversed(self.up), reversed(self.fuse), reversed(skips)):
            features = fuse(torch.cat((skip, up(features)), dim=1))
        return self.output(features)


class ChannelNorm(nn.LayerNorm):
    """Apply LayerNorm over the channels of [B,C,T,X]."""

    def forward(self, field: Tensor) -> Tensor:
        """Normalize the C features at each location of a [B,C,T,X] field."""
        return super().forward(field.movedim(1, -1)).movedim(-1, 1)


class ConvNeXtBlock(nn.Module):
    """Depthwise convolution, pointwise channel mixing and learned residual scale."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            width,
            width,
            7,
            padding=3,
            groups=width,
        )
        self.mlp = nn.Sequential(
            nn.LayerNorm(width, eps=1e-6),
            nn.Linear(width, 4 * width),
            gelu(),
            nn.Linear(4 * width, width),
        )
        self.gamma = nn.Parameter(torch.full((width,), 1e-6))

    def forward(self, field: Tensor) -> Tensor:
        """Apply depthwise convolution and a channel MLP on [B,C,T,X] features."""
        delta = self.mlp(self.depthwise(field).movedim(1, -1)) * self.gamma
        return field + delta.movedim(-1, 1)


class ConvNeXtUNet(nn.Module):
    """Encoder/decoder with the upstream pre-downsampling skip convention."""

    def __init__(
        self,
        width: int = 32,
        stages: int = 4,
        depth: int = 2,
    ) -> None:
        super().__init__()
        self.stem = nn.Conv2d(
            1,
            width,
            3,
            padding=1,
        )
        self.down = nn.ModuleList()
        for level in range(stages):
            channels = width * 2**level
            self.down.append(
                nn.Sequential(
                    *(ConvNeXtBlock(channels) for _ in range(depth)),
                    ChannelNorm(channels, eps=1e-6),
                    nn.Conv2d(
                        channels,
                        channels * 2,
                        2,
                        stride=2,
                    ),
                )
            )
        top = width * 2**stages
        self.neck = nn.Sequential(*(ConvNeXtBlock(top) for _ in range(depth)))
        self.up = nn.ModuleList()
        for level in range(stages):
            channels = top // 2**level
            projection = nn.Conv2d(2 * channels, channels, 1) if level else nn.Identity()
            self.up.append(
                nn.Sequential(
                    projection,
                    *(ConvNeXtBlock(channels) for _ in range(depth)),
                    ChannelNorm(channels, eps=1e-6),
                    nn.ConvTranspose2d(
                        channels,
                        channels // 2,
                        2,
                        stride=2,
                    ),
                )
            )
        self.output = nn.Conv2d(
            width,
            1,
            3,
            padding=1,
        )

    def forward(self, field: Tensor) -> Tensor:
        """Map a float32 observation [B,1,T,X] to a prediction on the same grid."""
        features = self.stem(field)
        skips = []
        for stage in self.down:
            skips.append(features)
            features = stage(features)
        features = self.neck(features)
        for level, stage in enumerate(self.up):
            if level:
                features = torch.cat((features, skips[-level]), dim=1)
            features = stage(features)
        return self.output(features)
