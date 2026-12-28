"""Two CPU ranks test the training snapshot format and ZeRO-1 recovery."""

from pathlib import Path

import torch
import torch.distributed as dist

from pelican import checkpoint
from pelican.config import TrainConfig
from pelican.distributed import broadcast_replicated_state, sync_replicated_gradients
from pelican.train import optimizer_for, snapshot


def run(rank, path):
    dist.init_process_group("gloo", init_method=(path / "init").as_uri(), rank=rank, world_size=2)
    try:
        cfg = TrainConfig.read(Path(__file__).resolve().parents[1] / "configs/robodojo.toml")
        model = torch.nn.Linear(5, 3)
        broadcast_replicated_state(model)
        opt = optimizer_for(model, cfg)

        def advance(m, o):
            o.zero_grad()
            m(torch.full((5,), rank + 1.0)).sum().backward()
            sync_replicated_gradients(o.parameters)
            o.step()

        advance(model, opt)
        snapshot(path, 1, model, opt, dict(world_size=2))
        folder = path / "step-00001"
        restored = checkpoint.restore(torch.nn.Linear(5, 3), folder / "model")
        resumed = optimizer_for(restored, cfg)
        resumed.load_state_dict(torch.load(folder / f"optimizer-{rank:04d}.pt", weights_only=True))
        advance(model, opt)
        advance(restored, resumed)
        for p, q in zip(model.parameters(), restored.parameters()):
            assert torch.equal(p, q)
            rank0 = p.detach().clone()
            dist.broadcast(rank0, src=0)
            assert torch.equal(rank0, q)
    finally:
        dist.destroy_process_group()


def test_two_rank_resume(tmp_path):
    torch.multiprocessing.spawn(run, args=(tmp_path,), nprocs=2, join=True)
