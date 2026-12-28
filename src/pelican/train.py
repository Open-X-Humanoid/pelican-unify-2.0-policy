"""Launch replicated data parallel post-training under torchrun."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from . import checkpoint
from .config import TrainConfig
from .data import RoboDojo, seed_augmentations
from .distributed import broadcast_replicated_state, sync_replicated_gradients
from .model import load, seed_all
from .optim import MasterAdamW
from .sampling import WindowSampler


def backward(loss):
    """Use deterministic attention gradients without changing forward noise sampling."""
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        loss.backward()
    finally:
        torch.set_deterministic_debug_mode(previous)


def optimizer_for(model, cfg):
    pairs = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    opt = MasterAdamW(
        [p for _, p in pairs],
        names=[n for n, _ in pairs],
        lr=cfg.peak_lr,
        betas=tuple(cfg.betas),
        weight_decay=cfg.weight_decay,
    )
    # Include unused tensors in each rank's resume state, without a dummy update.
    for m in opt.masters:
        opt.inner.state[m] = dict(
            step=torch.zeros((), device=m.device),
            exp_avg=torch.zeros_like(m),
            exp_avg_sq=torch.zeros_like(m),
        )
    return opt


def snapshot(out, step, model, opt, run):
    # Only the model/ child is suitable for redistribution.
    pending = out / f".step-{step:05d}"
    target = out / f"step-{step:05d}"
    if opt.rank == 0:
        if target.exists():
            raise FileExistsError(target)
        pending.mkdir(parents=True)
    dist.barrier()
    torch.save(opt.state_dict(), pending / f"optimizer-{opt.rank:04d}.pt")
    if opt.rank == 0:
        checkpoint.save(model, pending / "model")
        (pending / "run.json").write_text(json.dumps(dict(run, completed=step), indent=2) + "\n")
    dist.barrier()
    if opt.rank == 0:
        pending.rename(target)
    dist.barrier()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run a single forward check or launch RoboDojo post-training with torchrun.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/robodojo.toml"),
        help="Recipe (default: %(default)s)",
    )
    parser.add_argument("--assets", type=Path, required=True, help="Shared release assets directory")
    parser.add_argument("--root", type=Path, required=True, help="RoboDojo demonstration root")
    parser.add_argument("--index", type=Path, required=True, help="NPZ index from pelican-prepare")
    parser.add_argument("--out", type=Path, help="Shared training output directory")
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument("--base", type=Path, help="Initial model directory")
    origin.add_argument("--resume", type=Path, help="Saved step directory containing run.json")
    parser.add_argument(
        "--forward-only", action="store_true", help="Check one real batch without an optimizer or writes"
    )
    args = parser.parse_args(argv)
    if not args.forward_only and args.out is None:
        parser.error("--out is required for training")
    return args


def launch_context(forward_only: bool) -> tuple[int, int, int]:
    """Allow standalone forward checks. Optimizer updates require a torchrun process group."""
    keys = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    if forward_only and not any(key in os.environ for key in keys):
        return 0, 1, 0
    if not all(key in os.environ for key in keys):
        raise SystemExit("Launch training with torchrun -m pelican.train or use --forward-only.")
    return int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])


def make_loader(dataset, cfg, rank, world, start):
    sampler = WindowSampler(dataset.index, rank, world, cfg.batch_per_rank, cfg.updates, start)
    return DataLoader(
        dataset,
        batch_size=cfg.batch_per_rank,
        sampler=sampler,
        num_workers=cfg.workers,
        worker_init_fn=seed_augmentations,
        multiprocessing_context="spawn" if cfg.workers else None,
        persistent_workers=bool(cfg.workers),
        pin_memory=True,
    )


def main():
    args = parse_args()
    rank, world, local_rank = launch_context(args.forward_only)
    cfg = TrainConfig.read(args.config)
    cfg.validate(world)
    if not args.forward_only:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.cuda.set_device(local_rank)
    dataset = RoboDojo(args.root, args.index)
    run = dict(config=asdict(cfg), world_size=world, index_sha256=checkpoint.sha(args.index))
    start = 0
    if args.resume:
        previous = json.loads((args.resume / "run.json").read_text())
        start = previous.pop("completed")
        if run != previous:
            raise ValueError("Resume requires matching recipe, world size and index")
    loader = make_loader(dataset, cfg, rank, world, start)
    model = load(args.base or args.resume / "model", args.assets, training=True, training_seed=cfg.seed)
    if args.forward_only:
        with torch.no_grad():
            loss = model(next(iter(loader)), start + 1)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            print("forward loss", loss.item(), flush=True)
        return
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    broadcast_replicated_state(model)
    opt = optimizer_for(model, cfg)
    if args.resume:
        opt.load_state_dict(
            torch.load(args.resume / f"optimizer-{rank:04d}.pt", map_location="cpu", weights_only=True)
        )
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=bool(args.resume))
    dist.barrier()
    for step, batch in enumerate(loader, start):
        opt.zero_grad(set_to_none=True)
        seed_all(int(np.random.SeedSequence([cfg.seed, step, rank]).generate_state(1)[0]))
        opt.param_groups[0]["lr"] = cfg.lr(step, world)
        loss = model(batch, step + 1)
        mean = loss.detach().clone()
        dist.all_reduce(mean)
        if not torch.isfinite(mean):
            raise FloatingPointError("Nonfinite loss")
        backward(loss)
        sync_replicated_gradients(opt.parameters)
        norm = torch.nn.utils.clip_grad_norm_(opt.parameters, cfg.max_grad_norm, error_if_nonfinite=True)
        opt.step()
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        step=step + 1, loss=mean.item() / world, lr=cfg.lr(step, world), norm=norm.item()
                    )
                ),
                flush=True,
            )
        if (step + 1) % cfg.save_every == 0 or step + 1 == cfg.updates:
            snapshot(args.out, step + 1, model, opt, run)


if __name__ == "__main__":
    main()
