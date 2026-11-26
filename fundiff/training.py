"""Training objectives and step-based experiments for the three Burgers model families."""

import os
import random
from argparse import Namespace
from copy import deepcopy
from dataclasses import asdict

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, DistributedSampler

from .checkpoints import load_fae, read_checkpoint, save_atomic
from .data import load_fields, observe, resize
from .models.coordinate import Autoencoder
from .models.factory import GRID_DIFFUSION, ModelSpec, build_model
from .physics import coordinate_residual, coordinates, derivatives
from .sampling import GridDiffusion, flow_pair


def coordinate_backward(
    model: Autoencoder,
    observed: Tensor,
    target: Tensor,
    queries: int,
    chunk: int,
    use_pde: bool,
) -> Tensor:
    """Accumulate the gradient of a single full query-batch loss in bounded memory.

    Args:
        model: Trainable encoder/continuous decoder pair.
        observed: Input grids [B,1,H,W].
        target: Clean supervision grid [B,1,T,X].
        queries: Number of distinct fine-grid coordinates sampled across the batch.
        chunk: Maximum query points per decoder graph.
        use_pde: Add Burgers residual and use the reference reconstruction weight.

    Returns:
        Detached scalar full-batch loss. Gradients accumulate in model parameters.
    """
    points = coordinates(target)
    if not 1 <= queries <= len(points) or chunk < 1:
        raise ValueError(
            f"Invalid query count/chunk ({queries}, {chunk}) for {len(points)} points."
        )
    indices = torch.randperm(len(points), device=target.device)[:queries]
    encoded = model.encoder(observed)
    # Backpropagate the encoder once after summing d(loss)/d(latent) over queries.
    latent = encoded.detach().requires_grad_()
    total = encoded.new_zeros(())
    for subset in indices.split(chunk):
        coords = points[subset]
        if use_pde:
            predicted, jac, xx = derivatives(
                model.decoder,
                latent,
                coords,
                training=True,
            )
            residual = coordinate_residual(predicted, jac, xx).square().sum()
        else:
            predicted = model.decoder(latent, coords)
            residual = 0
        error = (predicted - target.flatten(1)[:, subset]).square().sum()
        loss = ((100 if use_pde else 1) * error + residual) / (target.shape[0] * queries)
        loss.backward()
        total += loss.detach()
    encoded.backward(latent.grad)
    return total


def train_batch(
    model: nn.Module,
    spec: ModelSpec,
    field: Tensor,
    observed: Tensor,
    fae: nn.Module | None,
    schedule: GridDiffusion,
    args: Namespace,
) -> Tensor:
    """Differentiate one Burgers reconstruction or diffusion objective.

    Args:
        model: Trainable model selected by spec.
        spec: Architecture and PDE objective.
        field: Clean float32 [B,1,T,X] target.
        observed: Coarse observation [B,1,T/d,X/d].
        fae: Paired frozen autoencoder for DiT training.
        schedule: Discrete noise schedule for grid denoisers.
        args: Coordinate count and decoder chunk settings.

    Returns:
        Detached scalar loss after accumulating model gradients.
    """
    if spec.method == "fae":
        return coordinate_backward(
            model,
            observed,
            field,
            args.queries,
            args.chunk,
            spec.use_pde,
        )
    if spec.method == "dit":
        with torch.no_grad():
            target = fae.encoder(field)
            condition = fae.encoder(observed)
        time = torch.rand(len(field), device=field.device)
        state, velocity = flow_pair(target, torch.randn_like(target), time)
        loss = F.mse_loss(model(state, time, condition), velocity)
    else:
        shape = (spec.grid_size, spec.grid_size)
        context = resize(observed, shape)
        if spec.method == "cvit":
            # The released CViT script queries the interpolated observation for both inputs and labels.
            return coordinate_backward(
                model,
                context,
                context,
                args.queries,
                args.chunk,
                spec.use_pde,
            )
        target = resize(field, shape)
        if spec.method in GRID_DIFFUSION:
            time = torch.randint(len(schedule.betas), (len(target),), device=target.device)
            noise = torch.randn_like(target)
            state = schedule.corrupt(target, time, noise)
            prediction = model(state, time, context if model.conditional else None)
            loss = F.mse_loss(prediction, noise)
        else:
            loss = F.mse_loss(model(context), target)
    loss.backward()
    return loss.detach()


def train(args: Namespace) -> None:
    """Run a fresh, resumed, or weights-only fine-tuning experiment from CLI arguments."""
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(args.device)
    if world > 1:
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run_training(
            args,
            device,
            rank,
            world,
        )
    finally:
        if world > 1:
            dist.destroy_process_group()


def restore_training_state(
    model: nn.Module,
    ema: nn.Module | None,
    optimizer: torch.optim.Optimizer,
    spec: ModelSpec,
    run: dict,
    args: Namespace,
) -> tuple[int, str | None]:
    """Restore training state, distinguishing exact continuation from a new objective.

    Args:
        model: Model whose trainable parameters are restored.
        ema: Optional DDPM evaluation model with moving-average weights.
        optimizer: AdamW optimizer used for the current run.
        spec: Requested architecture and PDE variant.
        run: Settings controlling sampling, data order and optimization.
        args: CLI options specifying a resume or weights-only checkpoint.

    Returns:
        Completed update count and the FAE identity required for exact continuation.
    """
    start = 0
    parent = None
    if args.resume or args.init_from:
        parent = read_checkpoint(args.resume or args.init_from)
        previous = ModelSpec(**parent["spec"])
        if (previous.method, previous.profile) != (spec.method, spec.profile):
            raise ValueError(f"Checkpoint model {previous} is incompatible with {spec}.")
        model.load_state_dict(parent["model"])
        if ema is not None:
            ema.load_state_dict(parent["ema"])
        if args.resume:
            if previous != spec or parent["run"] != run:
                raise ValueError(
                    "Resume requires the saved model and training settings. Use --init-from for a new experiment."
                )
            optimizer.load_state_dict(parent["optimizer"])
            start = parent["step"]
    return start, parent["fae_hash"] if args.resume else None


def apply_update(
    model: nn.Module,
    ema: nn.Module | None,
    optimizer: torch.optim.Optimizer,
    loss: Tensor,
    world: int,
) -> None:
    """Average replica gradients, clip their global norm, then update model and EMA.

    Args:
        model: Trainable network with populated gradients.
        ema: Optional DDPM shadow model updated after each optimization step.
        optimizer: Optimizer with the learning rate set for this step.
        loss: Detached scalar; averaged across processes in-place for logging.
        world: Number of participating processes.
    """
    if world > 1:
        for parameter in model.parameters():
            if parameter.grad is not None:
                dist.all_reduce(parameter.grad)
                parameter.grad.div_(world)
        dist.all_reduce(loss)
        loss.div_(world)
    nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    optimizer.step()
    if ema is not None:
        with torch.no_grad():
            for average, current in zip(ema.parameters(), model.parameters(), strict=True):
                average.lerp_(current, 0.0005)


def run_training(
    args: Namespace,
    device: torch.device,
    rank: int,
    world: int,
) -> None:
    """Train with identical model initialization and rank-specific, step-indexed random draws."""
    spec = ModelSpec(args.method, args.profile, args.pde)
    grid = spec.method in GRID_DIFFUSION
    default_batch = {"dit": 128, "conditional-ddpm": 32}.get(spec.method, 16)
    batch_size = default_batch if args.batch_size is None else args.batch_size
    peak = args.lr if args.lr is not None else (1e-4 if grid else 1e-3)
    if (
        min(
            batch_size,
            args.steps,
            args.save_every,
            args.chunk,
            args.queries,
        )
        < 1
        or args.warmup < 0
        or peak <= 0
    ):
        raise ValueError(
            "Expected positive batch, steps, query, learning rate and save settings."
        )
    destination = args.output
    if destination.exists() and (
        args.resume is None or destination.resolve() != args.resume.resolve()
    ):
        raise FileExistsError(
            f"Checkpoint already exists: {destination}. Use --resume or a new --output."
        )
    torch.manual_seed(args.seed)
    model = build_model(spec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=1e-5)
    ema = deepcopy(model).requires_grad_(False) if grid else None
    schedule = GridDiffusion().to(device)
    fields = load_fields(args.data, args.split, train=True)
    sampler = DistributedSampler(
        fields,
        world,
        rank,
        seed=args.seed,
        drop_last=True,
    )
    loader = DataLoader(
        fields,
        batch_size=batch_size,
        sampler=sampler,
        drop_last=True,
        num_workers=args.workers,
    )
    if not len(loader):
        raise ValueError(
            f"Need at least {batch_size * world} training samples for this global batch size."
        )
    run = dict(
        seed=args.seed,
        split=args.split,
        data=str(args.data.resolve()),
        batch_size=batch_size,
        world_size=world,
        lr=peak,
        warmup=args.warmup,
        queries=args.queries,
    )
    start, parent_hash = restore_training_state(
        model,
        ema,
        optimizer,
        spec,
        run,
        args,
    )
    fae = None
    fae_hash = None
    if spec.method == "dit":
        if args.fae is None:
            raise ValueError("DiT training requires --fae pointing to its trained FAE.")
        fae, fae_hash = load_fae(
            args.fae,
            spec,
            device,
            parent_hash,
        )
    if start >= args.steps:
        raise ValueError(f"Expected --steps above restored step {start}.")
    epoch, offset = divmod(start, len(loader))
    step = start
    while step < args.steps:
        sampler.set_epoch(epoch)
        for index, field in enumerate(loader):
            if index < offset:
                continue
            step_seed = args.seed + 1_000_003 * step
            torch.manual_seed(step_seed + rank)
            factor = random.Random(step_seed).choice((1, 2, 5))
            field = field.to(device)
            observed = observe(field, factor)
            exponent = max(0, step - args.warmup) / (5000 if spec.method == "dit" else 2000)
            lr = peak * min(1, step / args.warmup if args.warmup else 1) * 0.9**exponent
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = train_batch(
                model,
                spec,
                field,
                observed,
                fae,
                schedule,
                args,
            )
            apply_update(
                model,
                ema,
                optimizer,
                loss,
                world,
            )
            step += 1
            if rank == 0 and (step == 1 or step % 100 == 0 or step == args.steps):
                print(
                    f"{spec.method} pde={spec.use_pde} step={step} loss={loss.item():.6g} lr={lr:.4g}",
                    flush=True,
                )
            if rank == 0 and (step % args.save_every == 0 or step == args.steps):
                save_atomic(
                    dict(
                        format=1,
                        spec=asdict(spec),
                        run=run,
                        step=step,
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        ema=ema.state_dict() if ema else None,
                        fae_hash=fae_hash,
                    ),
                    destination,
                )
            if step == args.steps:
                break
        offset = 0
        epoch += 1
