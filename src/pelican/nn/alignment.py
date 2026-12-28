"""Time, FPS, shape, and action contracts for the Cosmos VA path."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class CosmosVAAlignment:
    """RoboDojo video and action timing.

    The dataset samples video on a sparse grid while retaining dense actions.
    Cosmos mRoPE therefore receives separate vision and action rates.
    """

    canonical_fps: float = 30.0
    video_frames: int = 9
    video_frame_stride: int = 4
    action_steps: int = 32
    action_start_step: int = 1
    action_dim: int = 32
    vae_temporal_compression: int = 4
    vae_spatial_compression: int = 16
    dit_spatial_patch: int = 2
    canvas_height: int = 368
    canvas_width: int = 320

    @property
    def vision_fps(self) -> float:
        return self.canonical_fps / self.video_frame_stride

    @property
    def action_fps(self) -> float:
        return self.canonical_fps

    @property
    def video_offsets(self) -> tuple[int, ...]:
        return tuple(i * self.video_frame_stride for i in range(self.video_frames))

    @property
    def action_offsets(self) -> tuple[int, ...]:
        return tuple(self.action_start_step + i for i in range(self.action_steps))

    @property
    def horizon_steps(self) -> int:
        return self.action_offsets[-1]

    @property
    def horizon_seconds(self) -> float:
        return self.horizon_steps / self.canonical_fps

    @property
    def latent_frames(self) -> int:
        return 1 + (self.video_frames - 1) // self.vae_temporal_compression

    @property
    def latent_height(self) -> int:
        return self.canvas_height // self.vae_spatial_compression

    @property
    def latent_width(self) -> int:
        return self.canvas_width // self.vae_spatial_compression

    @property
    def token_grid(self) -> tuple[int, int]:
        p = self.dit_spatial_patch
        return -(-self.latent_height // p), -(-self.latent_width // p)

    def validate(self) -> None:
        errors: list[str] = []
        if self.canonical_fps <= 0:
            errors.append("canonical_fps must be positive")
        if self.video_frames < 2:
            errors.append("video_frames must include current and future frames")
        if self.video_frame_stride <= 0:
            errors.append("video_frame_stride must be positive")
        if self.action_start_step < 1:
            errors.append("action_start_step must be >=1; action[0] predicts the next step")
        if self.action_steps <= 0 or self.action_dim <= 0:
            errors.append("action_steps and action_dim must be positive")
        if (self.video_frames - 1) % self.vae_temporal_compression:
            errors.append(
                "video_frames must satisfy T=4k+1 for the Wan2.2 temporal VAE; "
                f"got T={self.video_frames}"
            )
        video_end = self.video_offsets[-1]
        action_end = self.action_offsets[-1]
        if video_end != action_end:
            errors.append(
                "video/action horizons do not close: "
                f"video ends at canonical step {video_end}, action at {action_end}"
            )
        # The Stage4 canvas has 23 latent rows; Cosmos zero-pads them to the DiT patch
        # and crops on unpatchify. Only that canvas is exempt from the full stride.
        from ..vision import CANVAS_WH

        spatial_stride = self.vae_spatial_compression * self.dit_spatial_patch
        stage4_canvas = (self.canvas_width, self.canvas_height) == CANVAS_WH and (
            self.vae_spatial_compression,
            self.dit_spatial_patch,
        ) == (16, 2)
        if not stage4_canvas and (
            self.canvas_height % spatial_stride or self.canvas_width % spatial_stride
        ):
            errors.append(
                f"canvas must be divisible by VAE*DiT spatial stride {spatial_stride} "
                f"(or be the Stage4 canvas {CANVAS_WH[0]}x{CANVAS_WH[1]}); "
                f"got {self.canvas_height}x{self.canvas_width}"
            )
        if errors:
            raise ValueError("Invalid Cosmos VA alignment:\n- " + "\n- ".join(errors))

    def validate_batch(
        self,
        video: torch.Tensor,
        actions: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> None:
        self.validate()
        if video.ndim != 5:
            raise ValueError(f"video must be [B,T,C,H,W], got {tuple(video.shape)}")
        if tuple(video.shape[1:3]) != (self.video_frames, 3):
            raise ValueError(f"video expected [B,{self.video_frames},3,H,W], got {tuple(video.shape)}")
        if tuple(video.shape[-2:]) != (self.canvas_height, self.canvas_width):
            raise ValueError(
                f"video canvas expected {self.canvas_height}x{self.canvas_width}, "
                f"got {tuple(video.shape[-2:])}"
            )
        if actions.ndim != 3 or tuple(actions.shape[1:]) != (
            self.action_steps,
            self.action_dim,
        ):
            raise ValueError(
                f"actions expected [B,{self.action_steps},{self.action_dim}], got {tuple(actions.shape)}"
            )
        if video.shape[0] != actions.shape[0]:
            raise ValueError("video and action batch sizes differ")
        if state is not None and (state.ndim != 2 or state.shape != (video.shape[0], self.action_dim)):
            raise ValueError(f"state expected [B,{self.action_dim}], got {tuple(state.shape)}")
        for name, tensor in (("video", video), ("actions", actions), ("state", state)):
            if tensor is not None and not torch.isfinite(tensor).all():
                raise ValueError(f"{name} contains NaN or Inf")

    def report(self) -> dict[str, Any]:
        out = asdict(self)
        out.update(
            vision_fps=self.vision_fps,
            action_fps=self.action_fps,
            video_offsets=list(self.video_offsets),
            action_offsets=list(self.action_offsets),
            horizon_seconds=self.horizon_seconds,
            latent_shape=[self.latent_frames, self.latent_height, self.latent_width],
            token_grid=list(self.token_grid),
        )
        return out


DEFAULT_D4_ALIGNMENT = CosmosVAAlignment()
DEFAULT_D4_ALIGNMENT.validate()
