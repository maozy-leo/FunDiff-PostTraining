"""Conditional and unconditional grid denoisers for the Burgers DDPM experiment."""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .coordinate import Attention, TokenBlock, gelu, position_grid


class TimeResidual(nn.Module):
    """Group-normalized residual convolutions with a per-sample time bias."""

    def __init__(
        self,
        inputs: int,
        outputs: int,
        time_width: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, inputs, eps=1e-4)
        self.conv1 = nn.Conv2d(
            inputs,
            outputs,
            3,
            padding=1,
        )
        self.time = nn.Linear(time_width, outputs)
        self.norm2 = nn.GroupNorm(8, outputs, eps=1e-4)
        self.conv2 = nn.Conv2d(
            outputs,
            outputs,
            3,
            padding=1,
        )
        self.skip = nn.Identity() if inputs == outputs else nn.Conv2d(inputs, outputs, 1)

    def forward(self, field: Tensor, time: Tensor) -> Tensor:
        """Condition [B,C,T,X] features on [B,D] time embeddings to produce [B,C_out,T,X]."""
        hidden = self.conv1(F.silu(self.norm1(field))) + self.time(time)[:, :, None, None]
        return self.conv2(F.silu(self.norm2(hidden))) + self.skip(field)


class GridAttention(nn.Module):
    """Attention over grid features with optional coarse-observation context."""

    def __init__(self, width: int, context_width: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-4)
        self.attention = Attention(
            width,
            8,
            context_width,
            bias=False,
            use_fused=True,
        )

    def forward(self, field: Tensor, context: Tensor | None) -> Tensor:
        """Attend from [B,C,T,X] to optional [B,L,D] context and restore the input shape."""
        height, width = field.shape[-2:]
        tokens = self.norm(field.flatten(2).transpose(1, 2))
        memory = tokens if context is None else context
        return (
            (tokens + self.attention(tokens, memory))
            .transpose(1, 2)
            .unflatten(-1, (height, width))
        )


class GridDenoiser(nn.Module):
    """U-Net predicting epsilon [B,1,T,X] for one scalar field and time per sample."""

    def __init__(
        self,
        conditional: bool,
        side: int = 256,
        widths: tuple[int, ...] = (32, 64, 128, 256),
        time_width: int = 256,
        blocks: int = 2,
        context_depth: int = 4,
    ) -> None:
        super().__init__()
        self.conditional = conditional
        self.blocks = blocks
        self.levels = len(widths)
        with np.load(Path(__file__).with_name("time_frequencies.npz")) as tables:
            if str(time_width) not in tables:
                raise ValueError(
                    f"Expected time_width 32 or 256 for the fixed Fourier basis, got {time_width}."
                )
            frequencies = tables[str(time_width)].copy()
        self.register_buffer("frequencies", torch.from_numpy(frequencies))
        self.time = nn.Sequential(
            nn.Linear(time_width, time_width),
            gelu(),
            nn.Linear(time_width, time_width),
            gelu(),
        )
        if conditional:
            self.context_patch = nn.Conv2d(
                1,
                time_width,
                16,
                stride=16,
            )
            self.position = nn.Parameter(position_grid(side // 16, time_width))
            self.context_blocks = nn.Sequential(
                *(TokenBlock(time_width, 8, 1) for _ in range(context_depth)),
                nn.LayerNorm(time_width),
            )
        self.stem = nn.Conv2d(
            1,
            widths[0],
            3,
            padding=1,
        )
        self.down = nn.ModuleList()
        self.reduce = nn.ModuleList()
        self.down_attention = nn.ModuleDict()
        skips = []
        channels = widths[0]
        for level, width in enumerate(widths):
            self.down.append(
                nn.ModuleList(
                    TimeResidual(channels, channels, time_width) for _ in range(blocks)
                )
            )
            skips.extend([channels] * blocks)
            if level >= len(widths) - 2:
                self.down_attention[str(level)] = GridAttention(
                    channels, time_width if conditional else channels
                )
            if level + 1 < len(widths):
                self.reduce.append(
                    nn.Conv2d(
                        channels,
                        width,
                        3,
                        stride=2,
                    )
                )
                channels = width
        self.middle1 = TimeResidual(channels, widths[-1], time_width)
        channels = widths[-1]
        self.middle_attention = GridAttention(
            channels, time_width if conditional else channels
        )
        self.middle2 = TimeResidual(channels, channels, time_width)
        self.up = nn.ModuleList()
        self.expand = nn.ModuleList()
        self.up_attention = nn.ModuleDict()
        for level, width in enumerate(reversed(widths)):
            residuals = nn.ModuleList()
            for _ in range(blocks):
                residuals.append(TimeResidual(channels + skips.pop(), width, time_width))
                channels = width
            self.up.append(residuals)
            if level < 2:
                self.up_attention[str(level)] = GridAttention(
                    width, time_width if conditional else width
                )
            if level + 1 < len(widths):
                # The source uses feature_depths[-i], including -0 at the first upsample.
                self.expand.append(
                    nn.Conv2d(
                        width,
                        widths[-level],
                        3,
                        padding=1,
                    )
                )
                channels = widths[-level]
        self.project = nn.Conv2d(
            channels,
            widths[0],
            3,
            padding=1,
        )
        self.fuse = TimeResidual(2 * widths[0], widths[0], time_width)
        self.output = nn.Sequential(
            nn.GroupNorm(8, widths[0], eps=1e-6),
            nn.SiLU(),
            nn.Conv2d(
                widths[0],
                1,
                3,
                padding=1,
            ),
        )

    def forward(
        self,
        field: Tensor,
        time: Tensor,
        context: Tensor | None = None,
    ) -> Tensor:
        """Predict grid noise, optionally given a resized observation [B,1,T,X]."""
        if self.conditional != (context is not None):
            raise ValueError(
                "Observation presence must match the denoiser's conditional setting."
            )
        phase = time.reshape(-1, 1) * (2 * torch.pi * self.frequencies)
        time = self.time(torch.cat((phase.sin(), phase.cos()), dim=-1))
        if context is not None:
            context = self.context_blocks(
                self.context_patch(context).flatten(2).transpose(1, 2) + self.position
            )
        field = self.stem(field)
        skips = [field]
        for level, blocks in enumerate(self.down):
            for index, block in enumerate(blocks):
                field = block(field, time)
                if index == self.blocks - 1 and str(level) in self.down_attention:
                    field = self.down_attention[str(level)](field, context)
                skips.append(field)
            if level < len(self.reduce):
                # SAME for a 3x3 stride-2 convolution on an even-sized grid.
                field = self.reduce[level](F.pad(field, (0, 1, 0, 1)))
        field = self.middle2(self.middle_attention(self.middle1(field, time), context), time)
        for level, blocks in enumerate(self.up):
            for block in blocks:
                field = block(torch.cat((field, skips.pop()), dim=1), time)
            if str(level) in self.up_attention:
                field = self.up_attention[str(level)](field, context)
            if level < len(self.expand):
                field = self.expand[level](
                    F.interpolate(field, scale_factor=2, mode="nearest")
                )
        field = self.fuse(torch.cat((self.project(field), skips.pop()), dim=1), time)
        return self.output(field)
