# FunDiff · Conditional Burgers Reconstruction

This repository ports the conditional Burgers reconstruction experiments from Sifan Wang et al.'s FunDiff from JAX/Flax to PyTorch. It includes FunDiff variants with and without a PDE loss, along with the original Burgers baselines. The grid-diffusion denoisers follow the FlaxDiff design. [Original FunDiff code](https://github.com/sifanexisted/fundiff/tree/72942febcb155031f19306661164506bda3ae3cb) · [FlaxDiff](https://github.com/AshishKumar4/FlaxDiff)

Open [the architecture guide](architecture.html) in a browser to explore tensor shapes, the FAE and DiT internals, the training sequence, and the `paper` and `smoke` configurations. The guide is a self-contained HTML file.

## Repository layout

```text
architecture.html           # Interactive architecture and training guide
fundiff/
├── models/
│   ├── coordinate.py        # FAE, conditional DiT, and CViT coordinate modules
│   ├── regression.py        # FNO, U-Net, ConvNeXt U-Net, and ViT
│   ├── operators.py         # AViT and DPOT
│   ├── grid_diffusion.py    # Conditional and unconditional DDPM denoisers
│   └── factory.py           # Model configuration and construction
├── data.py                  # Burgers data loading, splitting, and subsampling
├── physics.py               # Spacetime derivatives and Burgers residuals
├── training.py              # Training and fine-tuning
├── checkpoints.py          # Checkpoint persistence, restoration, and FAE/DiT pairing
├── sampling.py              # Latent flow integration and grid diffusion sampling
├── inference.py             # Field reconstruction from coarse observations
├── evaluation.py            # Reconstruction metrics and plots
└── __main__.py              # Training and evaluation CLI

burger_data.mat              # Local experiment dataset
requirement.txt              # Python dependencies
```
