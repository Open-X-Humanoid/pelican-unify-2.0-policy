"""Check the command line without allocating GPU memory or reading model weights."""

import sys
from pathlib import Path

import pytest
import torch

from pelican import data, train, verify

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ["--root", "data", "--index", "windows.npz", "--base", "Base", "--assets", "assets"]


def test_prepare_protects_existing_index(tmp_path):
    index = tmp_path / "existing.npz"
    index.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="index path"):
        data.prepare(tmp_path, index)
    assert index.read_bytes() == b"keep"


def test_verify_unknown_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["pelican-verify", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        verify.main()
    assert exc.value.code == 2
    assert "--local" in capsys.readouterr().err


def test_training_requires_output_and_torchrun(monkeypatch):
    with pytest.raises(SystemExit):
        train.parse_args(INPUTS)
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(SystemExit, match="torchrun"):
        train.launch_context(False)
    monkeypatch.setenv("RANK", "9")
    with pytest.raises(SystemExit, match="torchrun"):
        train.launch_context(True)
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert train.launch_context(False) == (9, 16, 1)


def test_standalone_forward_only(tmp_path, monkeypatch, capsys):
    class Dataset:
        index = None

        def __getitem__(self, index):
            return torch.tensor([1.0])

    def forward(batch, step):
        assert batch.shape == (1, 1) and step == 1
        assert not torch.is_grad_enabled()
        return batch.sum()

    monkeypatch.chdir(tmp_path)
    Path("windows.npz").touch()
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)
    args = ["pelican-train", *INPUTS, "--config", str(ROOT / "configs/smoke.toml"), "--forward-only"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(torch.cuda, "set_device", lambda rank: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train, "RoboDojo", lambda root, index: Dataset())
    monkeypatch.setattr(train, "WindowSampler", lambda *args: [0])
    monkeypatch.setattr(train, "load", lambda *args, **kwargs: forward)
    train.main()
    assert "forward loss 1.0" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == [tmp_path / "windows.npz"]
