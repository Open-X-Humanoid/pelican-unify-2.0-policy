"""ARX X5 observations and absolute link-6 targets in each arm's base frame."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

EE_SLOTS = (*range(7, 17), *range(39, 49))
JOINT_SLOTS = (*range(6), 14, *range(7, 13), 15)
ARMS = ("left", "right")
XYZ = (0, 1, 2, 10, 11, 12)
GRIP = (9, 19)
BASE_POSITIONS = ((-0.3, -0.45, 0.765), (0.3, -0.45, 0.765))
BASE_WXYZ = (0.707, 0.0, 0.0, 0.707)
BASE_ROTATION = Rotation.from_quat(np.asarray(BASE_WXYZ)[[1, 2, 3, 0]]).as_matrix()


def pose_to_base(pose, arm):
    pose = np.asarray(pose, dtype=np.float64)
    if (
        pose.ndim != 2
        or pose.shape[1] != 7
        or not np.isfinite(pose).all()
        or np.max(np.abs(pose[:, :3])) > 5
    ):
        raise ValueError("EE pose must be finite [T,xyz+wxyz] in metres")
    if not np.allclose(np.linalg.norm(pose[:, 3:], axis=-1), 1.0, atol=5e-4, rtol=0):
        raise ValueError("EE pose requires unit wxyz quaternions")
    rotation = BASE_ROTATION.T @ Rotation.from_quat(pose[:, [4, 5, 6, 3]]).as_matrix()
    position = (pose[:, :3] - BASE_POSITIONS[arm]) @ BASE_ROTATION
    return np.concatenate((position, rotation[:, :, 0], rotation[:, :, 1]), -1)


def read_ee_arrays(handle):
    """Read observed state and *command* action without shifting either array."""
    result = []
    for group in ("state", "action"):
        parts = []
        for arm, name in enumerate(ARMS):
            pose = pose_to_base(handle[f"{group}/{name}_ee_poses"][()], arm)
            grip = np.asarray(handle[f"{group}/{name}_ee_joint_states"], dtype=np.float64)
            if (
                grip.shape != (len(pose), 1)
                or not np.isfinite(grip).all()
                or np.any(grip < -1e-6)
                or np.any(grip > 1 + 1e-6)
            ):
                raise ValueError("EE gripper must be [T,1] in [0,1]")
            parts.extend((pose, np.clip(grip, 0, 1)))
        result.append(np.concatenate(parts, -1).astype(np.float32))
    if result[0].shape != result[1].shape or len(result[0]) < 2:
        raise ValueError("EE state/action lengths differ or episode is too short")
    return tuple(result)


class Normalizer:
    def __init__(self):
        data = json.loads(Path(__file__).with_name("stats.json").read_text())
        self.lo, self.hi = (torch.tensor(data[k]) for k in ("xyz_min", "xyz_max"))
        self.joint_lo, self.joint_hi = (torch.tensor(data[k]) for k in ("state_min", "state_max"))

    def observation(self, joints, ee):
        joint = torch.as_tensor(joints).float()
        if joint.shape != (14,) or not torch.isfinite(joint).all():
            raise ValueError("Expected finite joint state [14]")
        norm = (2 * (joint - self.joint_lo) / (self.joint_hi - self.joint_lo) - 1).clamp(-1, 1)
        state = torch.zeros(32)
        mask = torch.zeros(32, dtype=torch.bool)
        state[list(JOINT_SLOTS)] = norm
        mask[list(JOINT_SLOTS)] = True
        return dict(
            joint_state=state,
            joint_state_valid_mask=mask,
            ee_state=self.normalize(ee),
            ee_state_valid_mask=torch.ones(20, dtype=torch.bool),
        )

    def normalize(self, value):
        value = torch.as_tensor(value).float()
        if value.shape[-1] != 20 or not torch.isfinite(value).all():
            raise ValueError("Absolute EE requires finite [...,20] values")
        output = value.clone()
        lo, hi = self.lo.to(value), self.hi.to(value)
        output[..., XYZ] = 2 * (value[..., XYZ] - lo) / (hi - lo) - 1
        output[..., GRIP] = 2 * value[..., GRIP] - 1
        return output

    def denormalize(self, value):
        value = torch.as_tensor(value).float()
        if value.shape[-1] != 20 or not torch.isfinite(value).all():
            raise ValueError("Absolute EE requires finite [...,20] values")
        output = value.clone()
        lo, hi = self.lo.to(value), self.hi.to(value)
        output[..., XYZ] = (value[..., XYZ] + 1) / 2 * (hi - lo) + lo
        output[..., GRIP] = ((value[..., GRIP] + 1) / 2).clamp(0, 1)
        return output


def rotation6d_matrix(value):
    """Project predicted first two columns to SO(3); reject degenerate inputs."""
    value = np.asarray(value, dtype=np.float64)
    first, second = value[..., :3], value[..., 3:]
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(first_norm < 1e-8):
        raise ValueError("Degenerate EE rotation first column")
    first = first / first_norm
    second = second - (first * second).sum(-1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(second_norm < 1e-8):
        raise ValueError("Degenerate EE rotation second column")
    second = second / second_norm
    return np.stack((first, second, np.cross(first, second)), axis=-1)


def decode_actions(packed, normalizer):
    """Model future EE20 or packed64 -> absolute EE16 (environment/world wxyz).

    The clean prefix must already have been removed by sample_policy. Only EE
    slots are read. Joint predictions and current joint angles are never used.
    """
    packed = torch.as_tensor(packed).float()
    if packed.shape not in ((32, 64), (32, 20)) or not torch.isfinite(packed).all():
        raise ValueError("EE decode requires future32x64 or future32x20 after prefix removal")
    ee = packed[:, EE_SLOTS] if packed.shape[-1] == 64 else packed
    raw = normalizer.denormalize(ee).detach().cpu().numpy()
    commands = []
    for arm in range(2):
        offset = 10 * arm
        rotation = BASE_ROTATION @ rotation6d_matrix(raw[:, offset + 3 : offset + 9])
        quat_xyzw = Rotation.from_matrix(rotation).as_quat()
        quat = quat_xyzw[:, [3, 0, 1, 2]]
        quat = np.where(quat[:, :1] < 0, -quat, quat)
        position = raw[:, offset : offset + 3] @ BASE_ROTATION.T + BASE_POSITIONS[arm]
        commands.extend((position, quat, raw[:, offset + 9 : offset + 10]))
    return np.concatenate(commands, -1).astype(np.float32)


def native_to_ee20(native):
    """Simulator observed/executed EE16 -> the same physical EE20 as training."""
    native = np.asarray(native, dtype=np.float64)
    if native.ndim != 2 or native.shape[-1] != 16 or not np.isfinite(native).all():
        raise ValueError("Native EE requires finite [T,16] xyz/wxyz/gripper pairs")
    if np.any(native[:, (7, 15)] < 0) or np.any(native[:, (7, 15)] > 1):
        raise ValueError("Native EE grippers must be in [0,1]")
    return np.concatenate(
        [
            piece
            for arm in range(2)
            for piece in (
                pose_to_base(native[:, 8 * arm : 8 * arm + 7], arm),
                native[:, 8 * arm + 7 : 8 * arm + 8],
            )
        ],
        -1,
    ).astype(np.float32)
