"""Coordinate autoencoders and the latent flow. Fields use [B, 1, T, X]."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class FieldConfig:
    """Burgers FAE/DiT dimensions, with separate physical and flow time axes."""

    size: int = 200
    patch: int = 20
    width: int = 256
    slots: int = 100
    heads: int = 8
    depth: int = 8
    decoder_depth: int = 4
    frequency: float = 10.0


def position_1d(length: int, width: int) -> Tensor:
    """Return float32 sinusoidal features [length, width] in Flax order."""
    if width % 2:
        raise ValueError(f"Expected an even feature width, got {width}.")
    frequency = 10000.0 ** (-torch.arange(width // 2) / (width / 2))
    phase = torch.arange(length)[:, None] * frequency
    return torch.cat((phase.sin(), phase.cos()), dim=-1)


def position_grid(side: int, width: int) -> Tensor:
    """Return the reference patch position embedding [1, side², width]."""
    axis = position_1d(side, width // 2)
    rows = axis[:, None].expand(side, side, -1)
    return torch.cat((rows, rows.transpose(0, 1)), dim=-1).reshape(1, side * side, width)


def gelu() -> nn.GELU:
    return nn.GELU(approximate="tanh")


class TanhGELU(nn.Module):
    """Tanh-approximate GELU used for higher-order coordinate derivatives."""

    def forward(self, inputs: Tensor) -> Tensor:
        """Apply the tanh GELU formula elementwise.

        Args:
            inputs: Floating-point activations of any shape.

        Returns:
            GELU activations with the input shape and dtype.
        """
        inner = math.sqrt(2.0 / math.pi) * (inputs + 0.044715 * inputs.pow(3))
        # Keep autograd on the bounded tanh expression. Native tanh GELU's
        # double backward differentiates through 1 / cosh(inner), which can overflow.
        return 0.5 * inputs * (1.0 + torch.tanh(inner))


class Attention(nn.Module):
    """Multi-head attention on [batch, query/key tokens, features]."""

    def __init__(
        self,
        width: int,
        heads: int,
        context_width: int | None = None,
        bias: bool = True,
        use_fused: bool = False,
    ) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"Expected width divisible by heads, got {width}, {heads}.")
        self.heads = heads
        self.use_fused = use_fused
        self.query = nn.Linear(width, width, bias=bias)
        self.key = nn.Linear(context_width or width, width, bias=bias)
        self.value = nn.Linear(context_width or width, width, bias=bias)
        self.output = nn.Linear(width, width, bias=bias)

    def forward(self, query: Tensor, context: Tensor) -> Tensor:
        """Read context [B,L,Dc] at queries [B,Q,D], returning [B,Q,D]."""
        q = self.query(query).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k = self.key(context).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        v = self.value(context).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        if self.use_fused:
            attended = F.scaled_dot_product_attention(q, k, v)
        else:
            # Coordinate PDE losses need higher derivatives through attention.
            weights = ((q / math.sqrt(q.shape[-1])) @ k.transpose(-2, -1)).softmax(-1)
            attended = weights @ v
        return self.output(attended.transpose(1, 2).flatten(-2))


class TokenBlock(nn.Module):
    """Pre-norm self/cross attention with a GELU feed-forward residual."""

    def __init__(
        self,
        width: int,
        heads: int,
        expansion: int = 2,
        cross: bool = False,
        *,
        activation: Callable[[], nn.Module] = gelu,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(width, eps=1e-5)
        self.context_norm = nn.LayerNorm(width, eps=1e-5) if cross else None
        self.attention = Attention(width, heads)
        self.post_norm = nn.LayerNorm(width, eps=1e-5)
        self.mlp = nn.Sequential(
            nn.Linear(width, expansion * width),
            activation(),
            nn.Linear(expansion * width, width),
        )

    def forward(self, tokens: Tensor, context: Tensor | None = None) -> Tensor:
        """Update [B,L,D] tokens using their own or supplied [B,K,D] context."""
        query = self.query_norm(tokens)
        memory = self.context_norm(context) if self.context_norm is not None else query
        tokens = tokens + self.attention(query, memory)
        return tokens + self.mlp(self.post_norm(tokens))


class FieldEncoder(nn.Module):
    """Encode a scalar grid [B,1,T,X] into [B,L,D] patch or Perceiver tokens."""

    def __init__(self, config: FieldConfig, use_slots: bool = True) -> None:
        super().__init__()
        self.config = config
        width = config.width
        self.patch = nn.Conv2d(
            1,
            width,
            config.patch,
            stride=config.patch,
        )
        # The upstream TrainState optimizes the pos_emb collection along with params.
        self.position = nn.Parameter(position_grid(config.size // config.patch, width))
        self.slots = (
            nn.Parameter(torch.randn(config.slots, width) * 0.01) if use_slots else None
        )
        self.read = nn.ModuleList(
            TokenBlock(
                width,
                config.heads,
                1,
                True,
            )
            for _ in range(2 if use_slots else 0)
        )
        if use_slots:
            self.read_norm = nn.LayerNorm(width)
            self.input_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(
            TokenBlock(width, config.heads) for _ in range(config.depth)
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, field: Tensor) -> Tensor:
        """Encode [B,1,T,X] on a patch-aligned grid; return [B,L,D]."""
        patch_size = self.config.patch
        if (
            field.ndim != 4
            or field.shape[1] != 1
            or any(n % patch_size for n in field.shape[-2:])
        ):
            raise ValueError(
                f"Expected [B,1,T,X] with axes divisible by {patch_size}, got {field.shape}."
            )
        patches = self.patch(field)
        side = self.config.size // patch_size
        position = self.position.transpose(1, 2).reshape(
            1,
            self.config.width,
            side,
            side,
        )
        position = F.interpolate(
            position,
            patches.shape[-2:],
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        tokens = (patches + position).flatten(2).transpose(1, 2)
        if self.slots is not None:
            memory = tokens
            tokens = self.slots.expand(field.shape[0], -1, -1)
            for block in self.read:
                tokens = block(tokens, memory)
            tokens = self.input_norm(self.read_norm(tokens))
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)


class FieldDecoder(nn.Module):
    """Evaluate a continuous scalar field from a latent and (time, position) pairs."""

    def __init__(
        self,
        config: FieldConfig,
        *,
        activation: Callable[[], nn.Module] = gelu,
    ) -> None:
        super().__init__()
        width = config.width
        self.frequencies = nn.Parameter(torch.randn(2, width // 2) * config.frequency)
        self.project = nn.Linear(width, width)
        self.blocks = nn.ModuleList(
            TokenBlock(
                width,
                config.heads,
                cross=True,
                activation=activation,
            )
            for _ in range(config.decoder_depth)
        )
        self.norm = nn.LayerNorm(width)
        self.output = nn.Sequential(
            nn.Linear(width, width),
            activation(),
            nn.Linear(width, width),
            activation(),
            nn.Linear(width, 1),
        )

    def forward(self, latent: Tensor, coords: Tensor) -> Tensor:
        """Decode [B,L,D] at [Q,2] or per-sample [B,Q,2] coordinates to [B,Q]."""
        if coords.ndim not in (2, 3) or coords.shape[-1] != 2:
            raise ValueError(f"Expected coordinates [Q,2] or [B,Q,2], got {coords.shape}.")
        phase = coords @ self.frequencies
        query = torch.cat((phase.cos(), phase.sin()), -1).expand(latent.shape[0], -1, -1)
        memory = self.project(latent)
        for block in self.blocks:
            query = block(query, memory)
        return self.output(self.norm(query)).squeeze(-1)


class Autoencoder(nn.Module):
    """Pair the field encoder and decoder in one checkpoint."""

    def __init__(
        self,
        config: FieldConfig,
        use_slots: bool = True,
        *,
        use_pde: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = FieldEncoder(config, use_slots)
        self.decoder = FieldDecoder(config, activation=TanhGELU if use_pde else gelu)

    def forward(self, field: Tensor, coords: Tensor) -> Tensor:
        """Evaluate input fields [B,1,T,X] at coordinates, returning [B,Q]."""
        return self.decoder(self.encoder(field), coords)


class FlowBlock(nn.Module):
    """Time-modulated self-attention and MLP on latent tokens."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.modulate = nn.Sequential(gelu(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.modulate[-1].weight)
        nn.init.zeros_(self.modulate[-1].bias)
        self.norm = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.attention = Attention(width, heads)
        self.mlp = nn.Sequential(
            nn.Linear(width, 2 * width), gelu(), nn.Linear(2 * width, width)
        )

    def forward(self, tokens: Tensor, time: Tensor) -> Tensor:
        """Return [B,L,D] residual updates conditioned on [B,D] flow times."""
        shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = self.modulate(time)[
            :, None
        ].chunk(6, -1)
        query = self.norm(tokens) * (1 + scale) + shift
        tokens = tokens + gate * self.attention(query, query)
        return tokens + mlp_gate * self.mlp(self.norm(tokens) * (1 + mlp_scale) + mlp_shift)


class DiT(nn.Module):
    """Predict the conditional rectified-flow velocity [B,L,D]."""

    def __init__(self, config: FieldConfig) -> None:
        super().__init__()
        width = config.width
        self.position = nn.Parameter(position_1d(config.slots, width)[None])
        self.input = nn.Linear(width, width)
        self.condition = nn.Linear(width, width)
        self.register_buffer(
            "frequency", torch.exp(-math.log(10000) * torch.arange(128) / 128)
        )
        self.time = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(
            FlowBlock(width, config.heads) for _ in range(config.depth)
        )
        self.output = nn.Sequential(nn.LayerNorm(width, eps=1e-6), nn.Linear(width, width))

    def forward(
        self,
        latent: Tensor,
        time: Tensor,
        condition: Tensor,
    ) -> Tensor:
        """Map latent/condition [B,L,D] and flow time [B] to velocity [B,L,D]."""
        tokens = self.input(latent) + self.position + self.condition(condition)
        phase = time.reshape(-1, 1) * self.frequency
        time = self.time(torch.cat((phase.cos(), phase.sin()), dim=-1))
        for block in self.blocks:
            tokens = block(tokens, time)
        return self.output(tokens)
