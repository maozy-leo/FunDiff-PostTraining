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

## Training logs

Training writes timestamped events to the terminal and to `<output>.train.log`.
Each progress report includes the step, epoch, loss, learning rate, throughput,
elapsed time, and estimated time remaining. CUDA runs also report device memory,
and include GPU utilization and temperature when `nvidia-smi` is available.
Logs include checkpoint saves, interruptions, and errors. Resuming with the same
output appends to its log. In distributed training, rank zero reports progress
and metrics for its device.

```bash
python -m fundiff train fae --output runs/fae.pt --log-every 25
# In a second terminal:
tail -f runs/fae.pt.train.log
```

Pass `--keep-all-checkpoints` to retain each save in a numbered file such as
`runs/fae.pt.checkpoints/step-000001000.pt`. To resume the same history, pass its
latest numbered file to `--resume` and reuse the original `--output` and
`--keep-all-checkpoints` options.

## PDE training stability

On PyTorch 2.12.1, Burgers training with `--pde` stopped at the gradient check
even though the loss was finite. Backpropagating through the spatial second
derivative $u_{xx}$ requires third-order derivatives of the decoder activation.
The native tanh-approximate GELU backward can overflow in `cosh` and produce
NaN gradients. [PyTorch implementation](https://github.com/pytorch/pytorch/blob/v2.12.1/torch/csrc/autograd/FunctionsManual.cpp#L3221-L3250)

The PDE-enabled coordinate decoder now evaluates the same GELU formula using
`torch.tanh` directly, which avoids the overflowing backward path. Existing
checkpoints can resume with their saved model weights and optimizer state.
