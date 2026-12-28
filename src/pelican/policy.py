"""One ARX X5 environment per policy. Ingest every observed state at 25 Hz."""

from collections import deque

import numpy as np
import torch
from PIL import Image
from torch.utils.data import default_collate

from .actions import Normalizer, decode_actions, native_to_ee20
from .data import prompt
from .history import CHUNK_STEPS, MAX_CHUNKS, build_history, image_history
from .vision import CAMERAS, ROLES, SLOTS, full_boxes, prepare_view

EE_FIELDS = ("left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state")
JOINT_FIELDS = (
    "left_arm_joint_state",
    "left_ee_joint_state",
    "right_arm_joint_state",
    "right_ee_joint_state",
)


def frame(value, role):
    if isinstance(value, dict):
        value = value.get("color", value.get("rgb"))
    rgb = np.asarray(value)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] not in (3, 4):
        raise ValueError("Expected uint8 RGB or RGBA camera")
    im = prepare_view(Image.fromarray(rgb[:, :, :3]), role)
    return torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float() / 255


def unpack(state, fields, width):
    left, g1, right, g2 = (np.asarray(state[k]).ravel() for k in fields)
    if (len(left), len(g1), len(right), len(g2)) != (width, 1, width, 1):
        raise ValueError("Unexpected ARX X5 observation dimensions")
    grips = np.concatenate([g1, g2])
    if not np.isfinite(grips).all() or (grips < -1e-6).any() or (grips > 1 + 1e-6).any():
        raise ValueError("Invalid observed gripper")
    return np.concatenate([left, g1.clip(0, 1), right, g2.clip(0, 1)])


class Policy:
    """Track one ARX X5 episode and decode the model's predictions into simulator commands."""

    def __init__(self, model, seed: int = 0):
        self.model = model
        self.normalizer = Normalizer()
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        """Discard all observations and commands before starting a new episode."""
        self.t = -1
        self.calls = 0
        self.frames = {}
        self.states = deque(maxlen=MAX_CHUNKS * CHUNK_STEPS + 1)
        self.commands = deque(maxlen=MAX_CHUNKS)
        self.current = None
        self.anchor = None
        self.episode = None

    def update_obs(self, obs: dict) -> None:
        """Record the initial observation and the one following each executed command."""
        step = self.t + 1
        if obs.get("_step", step) != step or obs.get("_time_ns", step * 40_000_000) != step * 40_000_000:
            raise ValueError("Missing or duplicate step in 25 Hz history")
        if step and obs.get("_episode") != self.episode:
            raise ValueError("Reset at episode boundaries")
        state = obs["state"]
        ee = native_to_ee20(unpack(state, EE_FIELDS, 7)[None])[0]
        head = frame(obs["vision"][CAMERAS[0]], ROLES[0])
        if step % CHUNK_STEPS == 0:
            instruction = (
                obs.get("instruction") or obs.get("instructions") or obs.get("task_instruction")
            )
            if isinstance(instruction, (list, tuple)) and len(instruction) == 1:
                instruction = instruction[0]
            item = self.normalizer.observation(unpack(state, JOINT_FIELDS, 6), ee)
            item["prompts"] = prompt(instruction)
            views = [head] + [frame(obs["vision"][c], r) for c, r in zip(CAMERAS[1:], ROLES[1:])]
            if step == 0:
                self.anchor = views
            for k, current, first in zip(SLOTS, views, self.anchor):
                item["video_" + k] = current[None].expand(9, -1, -1, -1)
                item["video_anchor_" + k] = first[None]
            self.current = item
        self.t = step
        self.episode = obs.get("_episode")
        self.states.append(ee)
        self.frames[step] = head
        if step > 201:
            del self.frames[step - 201]

    def batch(self):
        if self.t != CHUNK_STEPS * self.calls or self.current is None:
            raise ValueError("Observe each of the 32 executed steps before requesting a chunk")
        past = np.concatenate(list(self.commands)) if self.commands else np.empty((0, 20), np.float32)
        item = dict(self.current)
        item.update(image_history(self.t, self.frames.__getitem__))
        item.update(build_history(np.stack(list(self.states)), past, len(past), self.normalizer))
        item.update(
            camera_valid_mask=torch.ones(3, dtype=torch.bool),
            camera_content_boxes=full_boxes(),
            ee_actions=torch.zeros(CHUNK_STEPS, 20),
            ee_action_valid_mask=torch.ones(20, dtype=torch.bool),
            action_time_valid_mask=torch.ones(CHUNK_STEPS, dtype=torch.bool),
            video_time_valid_mask=torch.ones(9, dtype=torch.bool),
        )
        return default_collate([item])

    @torch.inference_mode()
    def get_action(self) -> list[dict[str, np.ndarray]]:
        """Return 32 commands with a world-frame XYZ + WXYZ pose and gripper value per arm."""
        predicted = self.model.predict(self.batch(), seed=self.seed + self.calls, steps=10)
        commands = decode_actions(predicted[0], self.normalizer)
        self.commands.append(native_to_ee20(commands))
        self.calls += 1
        return [dict(zip(EE_FIELDS, (row[:7], row[7:8], row[8:15], row[15:]))) for row in commands]
