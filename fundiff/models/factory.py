"""Model families and parameter initialization for the published and smoke configs."""

import math
from dataclasses import dataclass

from torch import nn

from .coordinate import (
    Autoencoder,
    DiT,
    FieldConfig,
    FieldDecoder,
    FieldEncoder,
    FlowBlock,
    TokenBlock,
)
from .grid_diffusion import GridDenoiser
from .operators import DPOT, AViT
from .regression import FNO, ConvNeXtUNet, UNet, ViT

REGRESSION = ("fno", "unet", "convnext", "vit", "avit", "dpot", "cvit")
GRID_DIFFUSION = ("ddpm", "conditional-ddpm")
METHODS = ("fae", "dit", *REGRESSION, *GRID_DIFFUSION)


@dataclass(frozen=True)
class ModelSpec:
    """Serializable model identity shared by training, sampling and checkpoints."""

    method: str
    profile: str = "paper"
    use_pde: bool = False

    def __post_init__(self) -> None:
        if self.method not in METHODS or self.profile not in ("paper", "smoke"):
            raise ValueError(f"Invalid method/profile: {self.method}, {self.profile}")
        if self.use_pde and self.method not in ("fae", "dit", "cvit"):
            raise ValueError(
                "Training-time PDE constraints apply to FAE/CViT and the paired DiT."
            )

    @property
    def grid_size(self) -> int:
        return 32 if self.profile == "smoke" else 256

    def field_config(self) -> FieldConfig:
        """Return settings for a coordinate-based model or patch transformer."""
        regression = self.method in ("vit", "cvit")
        if self.profile == "smoke":
            return FieldConfig(
                size=32 if regression else 200,
                patch=4 if regression else 20,
                width=8,
                slots=4,
                heads=2,
                depth=1,
                decoder_depth=1,
                frequency=1,
            )
        if regression:
            return FieldConfig(size=256, patch=16, frequency=1)
        return FieldConfig()


def initialize(model: nn.Module) -> None:
    """Match Flax initialization distributions; draws use PyTorch's generator."""
    for layer in model.modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
            fan_in = (
                layer.in_features
                if isinstance(layer, nn.Linear)
                else (layer.in_channels // layer.groups) * math.prod(layer.kernel_size)
            )
            std = fan_in**-0.5 / 0.8796256610342398
            nn.init.trunc_normal_(
                layer.weight,
                std=std,
                a=-2 * std,
                b=2 * std,
            )
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    for layer in model.modules():
        if isinstance(layer, GridDenoiser) and layer.conditional:
            nn.init.xavier_uniform_(layer.context_patch.weight)
        if isinstance(layer, FieldEncoder):
            nn.init.xavier_uniform_(layer.patch.weight)
        if isinstance(layer, (TokenBlock, FlowBlock)):
            for dense in (layer.mlp[0], layer.mlp[-1]):
                nn.init.xavier_uniform_(dense.weight)
        if isinstance(layer, FlowBlock):
            nn.init.zeros_(layer.modulate[-1].weight)
            for dense in layer.attention.children():
                nn.init.xavier_uniform_(dense.weight)
        if isinstance(layer, FieldDecoder):
            for dense in layer.output[:-1:2]:
                nn.init.xavier_uniform_(dense.weight)
        if isinstance(layer, DiT):
            for dense in layer.time[::2]:
                nn.init.normal_(dense.weight, std=0.02)


def build_model(spec: ModelSpec) -> nn.Module:
    """Create the requested operator/denoiser with input and output shapes defined by its class."""
    small = spec.profile == "smoke"
    config = spec.field_config()
    constructors = {
        "fae": lambda: Autoencoder(config, use_pde=spec.use_pde),
        "dit": lambda: DiT(config),
        "cvit": lambda: Autoencoder(config, use_slots=False, use_pde=spec.use_pde),
        "vit": lambda: ViT(config),
        "fno": lambda: FNO(4, 3, 1) if small else FNO(),
        "unet": lambda: UNet(2 if small else 32),
        "convnext": lambda: ConvNeXtUNet(4, 2, 1) if small else ConvNeXtUNet(),
        "avit": lambda: (
            AViT(
                32,
                32,
                1,
                4,
            )
            if small
            else AViT()
        ),
        "dpot": lambda: (
            DPOT(
                32,
                8,
                1,
                4,
            )
            if small
            else DPOT()
        ),
    }
    if spec.method in GRID_DIFFUSION:
        conditional = spec.method == "conditional-ddpm"
        model = (
            GridDenoiser(
                conditional,
                32,
                (8, 16),
                32,
                1,
                1,
            )
            if small
            else GridDenoiser(conditional)
        )
    else:
        model = constructors[spec.method]()
    initialize(model)
    return model
