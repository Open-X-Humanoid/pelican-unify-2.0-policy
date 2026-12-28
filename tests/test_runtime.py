"""Check the optional Cosmos integration without building a model."""

import random
import sys
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from safetensors.torch import save

from pelican import model
from pelican.nn.compat import ensure_cosmos_python_compat, vae_safetensors


def test_training_seed_applied_after_runtime_init(monkeypatch):
    def init_script(*, training):
        assert training
        model.seed_all(0)

    def build(_):
        assert random.random() == random.Random(42).random()
        assert np.random.random() == np.random.RandomState(42).random_sample()
        assert torch.initial_seed() == 42
        torch.rand(5)
        return Mock()

    monkeypatch.setattr(model, "os", SimpleNamespace(environ={}))
    monkeypatch.setitem(
        sys.modules, "cosmos_framework.inference.common.init", SimpleNamespace(init_script=init_script)
    )
    monkeypatch.setitem(sys.modules, "pelican.nn.runtime", SimpleNamespace(build=build))
    monkeypatch.setattr(model, "restore", lambda net, _: net)
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            model.load("base", "assets", training=True, training_seed=42)
            expected = torch.Generator().manual_seed(42)
            torch.rand(5, generator=expected)
            assert torch.equal(torch.get_rng_state(), expected.get_state())
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def test_vae_reader_scope(monkeypatch):
    pytest.importorskip("cosmos_framework")
    ensure_cosmos_python_compat()
    from cosmos_framework.utils.easy_io.handlers import file_handlers

    previous = object()
    monkeypatch.setitem(file_handlers, "safetensors", previous)
    expected = torch.arange(4, dtype=torch.bfloat16)
    with vae_safetensors():
        reader = file_handlers["safetensors"]
        payload = BytesIO(save({"weight": expected}))
        actual = reader.load_from_fileobj(payload, map_location="cpu")
        torch.testing.assert_close(actual["weight"], expected, rtol=0, atol=0)
    assert file_handlers["safetensors"] is previous

    monkeypatch.delitem(file_handlers, "safetensors")
    with pytest.raises(RuntimeError, match="interrupted"):
        with vae_safetensors():
            raise RuntimeError("interrupted")
    assert "safetensors" not in file_handlers
