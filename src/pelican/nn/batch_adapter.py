"""Joint state, EE commands and video in one aligned conditioning sequence."""

from __future__ import annotations

from typing import Any

import torch

from ..actions import EE_SLOTS
from .alignment import CosmosVAAlignment


def compose_tshape(
    high: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    pad_value: float = 0.0,
) -> torch.Tensor:
    """Stage4 368x320 canvas: prepared main above, contained wrists in their content regions.

    Views must already have their exact content sizes (the reader prepares them with the
    Stage4 resize); nothing is resized here. ``pad_value`` fills the alignment padding:
    black RGB, or 1 for validity masks because padding is real supervised canvas.
    """
    from ..vision import VIEW_LAYOUT

    width, height = VIEW_LAYOUT["canvas_wh"]
    _, _, mw, mh = VIEW_LAYOUT["main_xywh"]
    if tuple(high.shape[-2:]) != (mh, mw):
        raise ValueError(f"main view must be {mh}x{mw}, got {tuple(high.shape[-2:])}")
    out = high.new_full((*high.shape[:-2], height, width), pad_value)
    out[..., :mh, :mw] = high
    for region, view in zip(VIEW_LAYOUT["regions"], (left, right)):
        x, y, w, h = region["xywh"]
        if tuple(view.shape[-2:]) != (h, w) or view.shape[:-2] != high.shape[:-2]:
            raise ValueError(f"{region['role']} view must be {h}x{w}, got {tuple(view.shape)}")
        out[..., y : y + h, x : x + w] = view
    return out


class BatchAdapter:
    alignment = CosmosVAAlignment(canonical_fps=25)
    mode = "wam"
    model_action_steps = 33
    action_prefix_steps = 1
    memory_anchor = True
    memory_anchor_frames = 2
    chunk_history_tokens = 48
    action_sequence_layout = "state_prefix33"
    condition_tokens = 256
    reserved_text_tokens = 304
    use_state_condition = True
    use_vit_context = True

    @staticmethod
    def _value(batch, key):
        return batch[key]

    def compose_video(self, batch, pad_value=0.0):
        return compose_tshape(
            batch["video_cam_high"],
            batch["video_cam_left_wrist"],
            batch["video_cam_right_wrist"],
            pad_value=pad_value,
        )

    def video_loss_mask(self, batch):
        if not batch["camera_valid_mask"].all():
            raise ValueError("All three ARX cameras are required")
        return torch.ones(len(batch["video_cam_high"]), 368, 320, dtype=torch.bool)

    def anchor_video(self, batch: dict[str, Any], device: torch.device) -> torch.Tensor:
        """Episode anchor canvas in Cosmos range ``[B,C,1,H,W]``, composed like the clip."""
        views = {
            key: self._value(batch, f"video_anchor_cam_{key[len('video_cam_') :]}")
            for key in ("video_cam_high", "video_cam_left_wrist", "video_cam_right_wrist")
        }
        anchor = self.compose_video(views).float()
        if anchor.ndim != 5 or anchor.shape[1] != 1:
            raise ValueError(f"anchor views must be [B,1,C,H,W], got {tuple(anchor.shape)}")
        if self.memory_anchor_frames == 2:
            story = self._value(batch, "history_storyboard").float()
            if story.shape != anchor.shape:
                raise ValueError("Storyboard must share the anchor canvas shape")
            anchor = torch.cat((anchor, story), dim=1)
        return (
            anchor.mul(2.0)
            .sub(1.0)
            .clamp(-1.0, 1.0)
            .permute(0, 2, 1, 3, 4)
            .to(device, non_blocking=True)
        )

    def history_inputs(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        chunks = torch.as_tensor(self._value(batch, "history_chunks")).float()
        state = torch.as_tensor(self._value(batch, "history_chunk_state")).float()
        mask = torch.as_tensor(self._value(batch, "history_chunk_mask"))

        k, d = self.chunk_history_tokens, 40
        if (
            chunks.ndim != 4
            or chunks.shape[1:] != (k, 32, d)
            or state.shape != (chunks.shape[0], k, d)
            or mask.shape != (chunks.shape[0], k)
            or mask.dtype != torch.bool
        ):
            raise ValueError(f"chunk history must be [B,{k},32,{d}], [B,{k},{d}] and bool [B,{k}]")
        if not torch.isfinite(chunks).all() or not torch.isfinite(state).all():
            raise ValueError("chunk history contains NaN or Inf")
        return dict(history_chunks=chunks, history_chunk_state=state, history_chunk_mask=mask)

    def build(self, batch, cosmos_model):
        from cosmos_framework.data.generator.action.utils.action_processing import (
            ActionProcessingRecord,
        )
        from cosmos_framework.data.generator.action.utils.transforms import (
            build_sequence_plan_from_mode,
        )

        from .action_sequence import prefix_sequence_plan, prepend_state

        high = self._value(batch, "video_cam_high")
        left = self._value(batch, "video_cam_left_wrist")
        right = self._value(batch, "video_cam_right_wrist")
        video = self.compose_video(batch).float()

        bsz = len(video)
        model_device = next(cosmos_model.net.parameters()).device
        if video.shape[1:] != (9, 3, 368, 320):
            raise ValueError("Expected nine frames at 368 by 320")
        video_cosmos = video.mul(2).sub(1).clamp(-1, 1).to(model_device)
        # Each arm occupies 32 slots. Slot 16 is shared by measured and predicted grippers.
        values = torch.zeros(bsz, 64)
        active = torch.zeros_like(values, dtype=torch.bool)
        joint_slots = [*range(7), *range(32, 39), 16, 48]
        values[:, EE_SLOTS] = batch["ee_state"]
        active[:, EE_SLOTS] = batch["ee_state_valid_mask"]
        values[:, joint_slots] = batch["joint_state"][:, :16]
        active[:, joint_slots] = batch["joint_state_valid_mask"][:, :16]
        values.masked_fill_(~active, 0.0)
        state = torch.cat((values, active.float()), -1)
        state_valid_mask = active.any(-1)
        prompts = batch.get("prompts", batch.get("language"))
        if isinstance(prompts, str):
            prompts = [prompts]
        if not isinstance(prompts, (list, tuple)) or len(prompts) != bsz:
            raise ValueError(f"prompts must contain one string per sample, got {type(prompts)}")

        sequence_plans = [
            build_sequence_plan_from_mode(
                mode=self.mode,
                video_length=self.alignment.video_frames,
                action_length=self.model_action_steps,
                has_text=True,
                video_temporal_downsample=self.alignment.vae_temporal_compression,
            )
            for _ in range(bsz)
        ]
        if self.action_prefix_steps:
            sequence_plans = [prefix_sequence_plan(plan) for plan in sequence_plans]
        if self.memory_anchor:
            from .memory_anchor import anchor_action_shift, shift_condition_indexes

            shift = anchor_action_shift(cosmos_model, self.alignment)
            for _ in range(self.memory_anchor_frames):
                sequence_plans = [shift_condition_indexes(plan, shift) for plan in sequence_plans]

        record_action_dim = 64
        targets = torch.zeros(bsz, 32, 64)
        targets[:, :, EE_SLOTS] = batch["ee_actions"]
        record_valid = torch.zeros(bsz, 64, dtype=torch.bool)
        record_valid[:, EE_SLOTS] = batch["ee_action_valid_mask"]
        if not torch.isfinite(targets).all() or not torch.isfinite(state).all():
            raise ValueError("Invalid action or state")
        actions_model, valid_model = prepend_state(targets, record_valid, state[:, :64])
        domain_ids = [0] * bsz
        actions_model = actions_model.to(model_device, non_blocking=True)
        valid_model = valid_model.to(model_device, non_blocking=True)
        # raw_action_dim is the full structural layout width, not valid.sum().
        # Both arm blocks contain intentional interior/trailing padding.
        raw_dims = torch.full((bsz,), record_action_dim, dtype=torch.int64, device=model_device)

        cosmos_batch = {
            "video_loss_spatial_mask": self.video_loss_mask(batch).to(model_device),
            cosmos_model.input_video_key: [x.unsqueeze(0) for x in video_cosmos.permute(0, 2, 1, 3, 4)],
            cosmos_model.input_caption_key: list(prompts),
            "action": [x for x in actions_model],
            "action_valid_mask": [x for x in valid_model],
            "raw_action_dim": [x for x in raw_dims],
            # Local actions are already in normalized canonical space. This
            # record tells Cosmos inference to remove only the model-width pad;
            # the downstream embodiment codec owns physical denormalization.
            "action_processing_record": [
                ActionProcessingRecord(
                    raw_action_dim=record_action_dim,
                    action_normalizer=None,
                    action_valid_mask=record_valid[index].detach().cpu(),
                )
                for index in range(bsz)
            ],
            "domain_id": [
                torch.tensor(value, dtype=torch.long, device=model_device) for value in domain_ids
            ],
            "mode": [self.mode] * bsz,
            "sequence_plan": sequence_plans,
            # Dummy IDs reserve exact soft-token slots in the Cosmos AR split.
            "text_token_ids": [
                torch.zeros(1, self.reserved_text_tokens, dtype=torch.long, device=model_device)
                for _ in range(bsz)
            ],
            "image_size": [
                torch.tensor(
                    [[self.alignment.canvas_height, self.alignment.canvas_width] * 2],
                    dtype=torch.float32,
                    device=model_device,
                )
                for _ in range(bsz)
            ],
            "fps": torch.full((bsz,), self.alignment.vision_fps, device=model_device),
            "conditioning_fps": torch.full((bsz,), self.alignment.vision_fps, device=model_device),
            "conditioning_fps_action": torch.full(
                (bsz,), self.alignment.action_fps, device=model_device
            ),
            "num_frames": torch.full(
                (bsz,), self.alignment.video_frames, dtype=torch.long, device=model_device
            ),
            "is_preprocessed": True,
        }
        conditioner_inputs = {
            "prompts": list(prompts),
            "cam_high": high[:, 0],
            "cam_left_wrist": left[:, 0],
            "cam_right_wrist": right[:, 0],
            "camera_valid_mask": batch.get("camera_valid_mask"),
            "state": state if self.use_state_condition else None,
            "state_valid_mask": (state_valid_mask if self.use_state_condition else None),
            "use_visual_context": self.use_vit_context,
        }
        if self.chunk_history_tokens:
            conditioner_inputs.update(self.history_inputs(batch))
        for key in ("qwen_history_images", "qwen_history_mask", "qwen_history_ages", "measured_history"):
            if key in batch:
                conditioner_inputs[key] = batch[key]
        return cosmos_batch, conditioner_inputs
