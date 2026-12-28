"""Causal RoboDojo history for command and observation inputs."""

import random

import numpy as np
import torch

from .actions import GRIP, XYZ
from .vision import prepare_frames


def indices(start):
    return sorted({0, max(0, start - 64), max(0, start - 32), start}), [
        max(0, start - int(s * 25)) for s in (8, 4, 2, 1)
    ]


def image_history(start, main_at):
    q, story = indices(start)
    images = torch.zeros(4, 3, 240, 320)
    mask = torch.zeros(4, dtype=torch.bool)
    ages = torch.zeros(4)
    images[: len(q)] = torch.stack([main_at(i) for i in q])
    mask[: len(q)] = True
    ages[: len(q)] = torch.tensor([(start - i) / 25 for i in q])
    tiles, _ = prepare_frames(torch.stack([main_at(i) for i in story]), (184, 160))
    grid = torch.cat([torch.cat([tiles[0], tiles[1]], -1), torch.cat([tiles[2], tiles[3]], -1)], -2)[
        None
    ]
    return dict(
        qwen_history_images=images,
        qwen_history_mask=mask,
        qwen_history_ages=ages,
        history_storyboard=grid,
        history_qwen_frame_ids=torch.tensor(q + [-1] * (4 - len(q))),
        history_story_frame_ids=torch.tensor(story),
    )


def measured_history(ee_state, ee_action, start, normalizer, mask):
    result = torch.zeros(48, 129)
    for k in torch.nonzero(mask).flatten().tolist():
        lo = start - 32 * (k + 1)
        ids = [lo, lo + 16, lo + 32]
        assert 0 <= lo and ids[-1] <= start
        values = normalizer.normalize(ee_state[ids])
        valid = torch.ones(3, 20)
        ages = torch.tensor([(start - i) / 25 for i in ids])
        result[k, :123] = torch.cat([values, valid, ages[:, None]], -1).flatten()
        commands = normalizer.normalize(ee_action[[lo, lo + 31]])
        for arm, off in enumerate((9, 19)):
            result[k, 123 + 3 * arm : 126 + 3 * arm] = torch.tensor(
                [commands[0, off], commands[-1, off], 1.0]
            )
    return result


MAX_CHUNKS, CHUNK_STEPS = 48, 32
MEMORY_AUGMENT = dict(
    anchor_drop_p=0.1, history_drop_p=0.1, history_truncate_p=0.1, history_noise_std=0.02
)


def slice_history(state, action, start, *, max_chunks=MAX_CHUNKS, chunk_steps=CHUNK_STEPS):
    """Full chunks ending at ``start``: k=1..min(K, start//32), chunk k = action[start-32k : start-32(k-1)]."""
    if not 0 <= start < len(state):
        raise IndexError("History start must lie inside the episode")
    count = min(max_chunks, start // chunk_steps)
    begins = [start - chunk_steps * k for k in range(1, count + 1)]
    commands = (
        np.stack([action[b : b + chunk_steps] for b in begins])
        if count
        else (np.zeros((0, chunk_steps, state.shape[-1]), np.float32))
    )
    return commands.astype(np.float32, copy=False), state[begins].astype(np.float32, copy=False)


def augment_joint_history(item, rng, *, drop_p, truncate_p, noise_std):
    """Training-only exposure-bias guard: whole-history drop, recent-m truncation, command noise."""
    mask = item["history_chunk_mask"].clone()
    count = int(mask.sum())
    if count and rng.random() < drop_p:
        mask[:] = False
    elif count > 1 and rng.random() < truncate_p:
        mask[rng.randint(1, count - 1) :] = False
    chunks = item["history_chunks"].clone()
    if noise_std > 0 and mask.any():
        draw = np.random.default_rng(rng.getrandbits(64))
        noise = torch.from_numpy(
            draw.normal(0.0, noise_std, (int(mask.sum()), CHUNK_STEPS, 20)).astype(np.float32)
        )
        chunks[mask] = chunks[mask] + noise
    chunks[~mask] = 0
    state = torch.where(mask[:, None], item["history_chunk_state"], 0)
    return dict(history_chunks=chunks, history_chunk_state=state, history_chunk_mask=mask)


def encode_history(commands, states, normalizer, *, max_chunks=48):
    commands, states = torch.as_tensor(commands).float(), torch.as_tensor(states).float()
    count = len(commands)
    if commands.shape != (count, 32, 20) or states.shape != (count, 20) or count > max_chunks:
        raise ValueError("Absolute EE history needs [k,32,20] commands and [k,20] start states")
    chunks, start_state = torch.zeros(max_chunks, 32, 20), torch.zeros(max_chunks, 20)
    chunks[:count], start_state[:count] = normalizer.normalize(commands), normalizer.normalize(states)
    return dict(
        history_chunks=chunks,
        history_chunk_state=start_state,
        history_chunk_mask=torch.arange(max_chunks) < count,
    )


def augment_history(item, rng, *, drop_p, truncate_p, noise_std):
    result = augment_joint_history(item, rng, drop_p=drop_p, truncate_p=truncate_p, noise_std=0)
    mask = result["history_chunk_mask"]
    if noise_std > 0 and mask.any():
        dims = XYZ + GRIP
        draw = np.random.default_rng(rng.getrandbits(64))
        noise = torch.from_numpy(
            draw.normal(0.0, noise_std, (int(mask.sum()), 32, 8)).astype(np.float32)
        )
        active = result["history_chunks"][mask].clone()
        active[..., dims] += noise
        active[..., GRIP] = active[..., GRIP].clamp(-1, 1)
        result["history_chunks"][mask] = active
    return result


def build_history(states, commands, start, normalizer, augment=False):
    hist = encode_history(*slice_history(states, commands, start), normalizer)
    if augment:
        hist = augment_history(hist, random, drop_p=0.1, truncate_p=0.1, noise_std=0.02)
    mask = hist["history_chunk_mask"]
    hist["measured_history"] = measured_history(states, commands, start, normalizer, mask)
    for key in ("history_chunks", "history_chunk_state"):
        x = hist[key]
        valid = mask.view(-1, *([1] * (x.ndim - 1))).expand_as(x)
        hist[key] = torch.cat([x.masked_fill(~valid, 0), valid.float()], -1)
    return hist
