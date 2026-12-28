"""Strict, streaming restore of indexed safetensors."""

import hashlib
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open

INDEX = "model.safetensors.index.json"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(folder):
    root = Path(folder)
    index = json.loads((root / INDEX).read_text())
    mapping = index["weight_map"]
    if not mapping or any(
        not re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", f) for f in mapping.values()
    ):
        raise ValueError("Invalid safetensors index")
    return mapping, index["metadata"]["total_size"]


def verify(folder):
    root = Path(folder)
    mapping, _ = manifest(root)
    checks = json.loads((root / "weights.sha256.json").read_text())
    if set(checks) != set(mapping.values()) | {INDEX}:
        raise ValueError("Checksum list does not cover the release")
    for name, expected in checks.items():
        if sha(root / name) != expected:
            raise ValueError("Checksum mismatch for " + name)
    return len(mapping)


@torch.no_grad()
def restore(model, folder):
    root = Path(folder)
    mapping, total = manifest(root)
    state = model.state_dict()
    if set(state) != set(mapping):
        raise ValueError(f"Checkpoint mismatch: {sorted(set(state) ^ set(mapping))[:10]}")
    count = 0
    for name in sorted(set(mapping.values())):
        with safe_open(root / name, framework="pt") as f:
            if set(f.keys()) != {k for k, file in mapping.items() if name == file}:
                raise ValueError("Shard mismatch in " + name)
            for key in f.keys():
                t = f.get_tensor(key)
                if t.shape != state[key].shape or t.dtype != state[key].dtype:
                    raise ValueError("Shape or dtype mismatch for " + key)
                state[key].copy_(t)
                count += t.nbytes
    if count != total:
        raise ValueError("Unexpected model size")
    return model


@torch.no_grad()
def save(model, folder, *, shard_bytes=4_000_000_000):
    """Save model tensors only. Refuse to overwrite existing releases."""
    from safetensors.torch import save_file

    root = Path(folder)
    root.mkdir(parents=True, exist_ok=False)
    state = model.state_dict()
    groups = [[]]
    used = total = 0
    for k, t in sorted(state.items()):
        if groups[-1] and used + t.nbytes > shard_bytes:
            groups.append([])
            used = 0
        groups[-1].append(k)
        used += t.nbytes
        total += t.nbytes
    mapping, checks = {}, {}
    for i, keys in enumerate(groups, 1):
        name = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
        save_file(
            {k: state[k].detach().to("cpu", copy=True).contiguous() for k in keys},
            root / name,
            metadata={"format": "pt"},
        )
        mapping.update({k: name for k in keys})
        checks[name] = sha(root / name)
    index = {"metadata": {"total_size": total}, "weight_map": mapping}
    (root / INDEX).write_text(json.dumps(index, sort_keys=True, indent=2) + "\n")
    checks[INDEX] = sha(root / INDEX)
    (root / "weights.sha256.json").write_text(json.dumps(checks, sort_keys=True, indent=2) + "\n")
