import copy
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from pelican import checkpoint
from pelican.config import TrainConfig
from pelican.sampling import WindowSampler, full_density, gripper_core
from pelican.train import backward, make_loader, optimizer_for

ROOT = Path(__file__).resolve().parents[1]
CONFIG = TrainConfig.read(ROOT / "configs/robodojo.toml")


@pytest.mark.parametrize("previous", [0, 1, 2])
def test_backward_scopes_determinism(previous):
    saved = torch.get_deterministic_debug_mode()
    try:
        torch.set_deterministic_debug_mode(previous)
        p = torch.tensor(2.0, requires_grad=True)
        modes = []

        def record_mode(grad):
            modes.append(torch.get_deterministic_debug_mode())
            return grad

        p.register_hook(record_mode)
        loss = p.square()
        backward(loss)
        assert modes == [2] and p.grad.item() == 4
        assert torch.get_deterministic_debug_mode() == previous
        with pytest.raises(RuntimeError):
            backward(loss)
        assert torch.get_deterministic_debug_mode() == previous
    finally:
        torch.set_deterministic_debug_mode(saved)


def test_reference_scheduler_rounding():
    # Reconstruct the reference grid and the original LambdaLR conversion.
    peak = CONFIG.peak_lr
    rates = [peak * n / 125 for n in range(1, 126)]
    for start, end, high, low in [(125, 20000, peak, 3e-7), (20000, 25000, 3e-7, 1e-7)]:
        for n in range(end - start):
            phase = n / (end - start)
            rates.append(low + (high - low) * 0.5 * (1 + math.cos(math.pi * phase)))
    rates.append(1e-7)
    for step in range(CONFIG.updates):
        position = step * 768 / 1152
        i = int(position)
        weight = position - i
        rate = rates[i] * (1 - weight) + rates[i + 1] * weight
        assert CONFIG.lr(step, 96) == peak * (rate / peak)


def test_lr_and_budget():
    CONFIG.validate(96)
    assert CONFIG.lr(0, 96) == pytest.approx(1e-4 / 125)
    assert CONFIG.lr(30000, 96) == pytest.approx(3e-7)
    assert CONFIG.lr(37500, 96) == pytest.approx(1e-7)
    with pytest.raises(ValueError):
        CONFIG.validate(97)


def test_event_mass():
    raw = np.zeros((201, 2))
    raw[68:] = 1.0
    events, _ = gripper_core(raw)
    density, _ = full_density(events)
    assert len(events) == 200 and len(density) == 169
    assert density.sum() == pytest.approx(len(density))
    assert density.min() >= 0.5 and density.max() <= 3.000001


class Draw:
    def draw(self, step):
        return np.arange(1152) + step * 1152


def test_reference_worker_streams():
    class Dataset:
        index = Draw()

    # First augmentation draws for each worker in the original two-worker recipe.
    expected = [
        (0.9572264289412593, 3448033793118088416),
        (0.3189728618306037, 17082859879949245599),
    ]
    state = random.getstate()
    try:
        for rank in (0, 95):
            loader = make_loader(Dataset(), CONFIG, rank, 96, 0)
            for worker, draws in enumerate(expected):
                random.seed(1000 + rank)
                loader.worker_init_fn(worker)
                assert (random.random(), random.getrandbits(64)) == draws
    finally:
        random.setstate(state)


def test_repartition_and_seek():
    index = Draw()
    expected = list(WindowSampler(index, 0, 1, 768, 3))
    ranks = [list(WindowSampler(index, i, 96, 8, 3)) for i in range(96)]
    assert np.array(ranks).reshape(96, 3, 8).transpose(1, 0, 2).flatten().tolist() == expected
    assert sorted(expected) == list(range(2304))
    assert list(WindowSampler(index, 3, 96, 8, 3, 2)) == ranks[3][-8:]


def test_release_io_and_corruption(tmp_path):
    a, b = torch.nn.Linear(5, 4), torch.nn.Linear(5, 4)
    root = tmp_path / "release"
    checkpoint.save(a, root, shard_bytes=16)
    assert checkpoint.verify(root) == 2
    assert len(list(root.glob("*.safetensors"))) == 2
    checkpoint.restore(b, root)
    torch.testing.assert_close(a.state_dict(), b.state_dict())
    with pytest.raises(ValueError):
        checkpoint.restore(torch.nn.Linear(3, 4), root)
    with pytest.raises(FileExistsError):
        checkpoint.save(b, root)
    next(root.glob("*.safetensors")).write_bytes(b"bad")
    with pytest.raises(ValueError):
        checkpoint.verify(root)


def test_optimizer_resume():
    a = torch.nn.Linear(4, 2, dtype=torch.bfloat16)
    opt = optimizer_for(a, CONFIG)

    def update(model, optimizer):
        optimizer.zero_grad()
        model(torch.ones(4, dtype=torch.bfloat16)).sum().backward()
        optimizer.step()

    update(a, opt)
    b = copy.deepcopy(a)
    resumed = optimizer_for(b, CONFIG)
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    update(a, opt)
    update(b, resumed)
    for x, y in zip(opt.masters, resumed.masters):
        assert x.dtype == torch.float32
        torch.testing.assert_close(x, y, rtol=0, atol=0)
