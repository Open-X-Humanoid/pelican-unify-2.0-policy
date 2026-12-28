"""Encode two clean prefix latents for the episode start and the recent storyboard."""

from contextlib import contextmanager
from dataclasses import replace

import torch
import torch.nn as nn

ANCHOR_VERSION = "wan_clean_latent_v1"
ANCHOR_TIME_POSITION = -1  # latent-frame units, relative to t0


class MemoryAnchorEmbedding(nn.Module):
    """Single zero-init factor in latent space, followed by the trainable vae2llm."""

    def __init__(self, latent_channels, device=None):
        super().__init__()
        self.embed = nn.Parameter(torch.zeros(latent_channels, device=device, dtype=torch.float32))

    def forward(self, latent, index=0):
        shape = [1] * latent.ndim
        shape[latent.ndim - 4] = -1
        param = self.embed if index == 0 else self.story_embed
        return latent + param.view(shape).to(latent)


def anchor_action_shift(cosmos_model, alignment):
    """Action steps spanning one latent frame on Cosmos's mRoPE clock."""
    expert = getattr(getattr(cosmos_model, "config", None), "diffusion_expert_config", None)
    if not getattr(expert, "enable_fps_modulation", False):
        return 1  # integer latent and action indices advance together
    steps = alignment.vae_temporal_compression * alignment.action_fps / alignment.vision_fps
    if steps != int(steps):
        raise ValueError(f"One latent frame must span an integer number of action steps, got {steps}")
    return int(steps)


def shift_condition_indexes(plan, action_shift):
    """Prepend the anchor latent: clean {anchor, t0}, losses stay on t1, t2, actions keep t0 alignment."""
    return replace(
        plan,
        condition_frame_indexes_vision=[0] + [i + 1 for i in plan.condition_frame_indexes_vision],
        action_start_frame_offset=plan.action_start_frame_offset - ANCHOR_TIME_POSITION * action_shift,
    )


@contextmanager
def memory_anchor_latents(cosmos, anchors, embedding):
    """Shadow the vision encode hook with per-sample anchor pixels in [-1,1] ``[B,C,1,H,W]``."""
    if cosmos.config.diffusion_expert_config.vision_temporal_position_mode != "latent_index":
        raise ValueError("The anchor time position is defined on latent_index packing")
    original_encode = cosmos._encode_vision_x0_tokens
    had_override = "_encode_vision_x0_tokens" in cosmos.__dict__
    previous = cosmos.__dict__.get("_encode_vision_x0_tokens")
    state = {}
    prefix_frames = anchors.shape[2]

    def encode(
        raw_state_vision,
        num_vision_items_per_sample,
        vision_condition_indexes,
        num_views_per_vision_item=None,
        frames_per_vision_item=None,
    ):
        if (
            num_vision_items_per_sample is not None
            or num_views_per_vision_item is not None
            or len(raw_state_vision) != anchors.shape[0]
        ):
            raise ValueError("Memory anchor requires one single-view clip per sample")
        window_indexes = None
        if vision_condition_indexes is not None:
            # The window clip keeps its own indexes, so causal prefix encoding still applies.
            window_indexes = [
                [i - prefix_frames for i in indexes if i >= prefix_frames]
                for indexes in vision_condition_indexes
            ]
        clips = original_encode(raw_state_vision, None, window_indexes, None, None)
        result = []
        for clip, anchor in zip(clips, anchors):
            time_dim = clip.ndim - 3
            prefixes = []
            for i in range(prefix_frames):
                with torch.no_grad():
                    latent = cosmos._encode_vision_item(
                        anchor[None, :, i : i + 1].to(device=clip.device),
                        num_views=1,
                        frames_per_view=None,
                    )
                if (
                    latent.shape[time_dim] != 1
                    or latent.shape[:time_dim] != clip.shape[:time_dim]
                    or latent.shape[time_dim + 1 :] != clip.shape[time_dim + 1 :]
                ):
                    raise ValueError(
                        f"Anchor latent {tuple(latent.shape)} does not match clip {tuple(clip.shape)}"
                    )
                prefixes.append(embedding(latent.to(clip), index=i))
            result.append(torch.cat((*prefixes, clip), dim=time_dim))
        state["encoded"] = True
        return result

    cosmos._encode_vision_x0_tokens = encode
    try:
        yield state
    finally:
        if had_override:
            cosmos._encode_vision_x0_tokens = previous
        else:
            del cosmos._encode_vision_x0_tokens
