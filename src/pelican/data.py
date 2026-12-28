"""Official RoboDojo HDF5 episodes. Paths are relative to the user's dataset root."""

import argparse
import random
from bisect import bisect_right
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .actions import Normalizer, read_ee_arrays
from .history import MEMORY_AUGMENT, build_history
from .sampling import RECIPE, CoreIndex, gripper_core
from .vision import full_boxes, image_window

JOINT_FIELDS = (
    "left_arm_joint_states",
    "left_ee_joint_states",
    "right_arm_joint_states",
    "right_ee_joint_states",
)


def seed_augmentations(worker_id: int) -> None:
    """Replay each worker's color, anchor and history draws across model loaders."""
    # The history noise generator also draws its seed from Python's random module.
    random.seed(RECIPE["augmentation_seed"] + worker_id)


def prompt(instruction):
    if isinstance(instruction, bytes):
        instruction = instruction.decode()
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Missing instruction")
    return f"Robot embodiment: arx_x5. Task: {instruction.strip()}"


def targets(commands, start):
    count = min(32, len(commands) - 1 - start)
    if start < 0 or count <= 0:
        raise IndexError(start)
    valid = torch.arange(32) < count
    return commands[start + np.arange(32).clip(max=count - 1)], valid


def sample(handle, start, normalizer, *, augment):
    state, commands = read_ee_arrays(handle)
    future, valid = targets(commands, start)
    joints = np.concatenate([handle["state/" + field][start] for field in JOINT_FIELDS]).astype(
        np.float32
    )
    item = normalizer.observation(joints, state[start])
    item.update(
        ee_actions=normalizer.normalize(future),
        ee_action_valid_mask=torch.ones(20, dtype=torch.bool),
        action_time_valid_mask=valid,
        prompts=prompt(handle["instruction"][()]),
        camera_content_boxes=full_boxes(),
    )
    anchor = start if augment and random.random() < MEMORY_AUGMENT["anchor_drop_p"] else 0
    item.update(
        image_window(handle, start, len(state), augment=augment, fast_tensor=True, anchor_index=anchor)
    )
    item.update(build_history(state, commands, start, normalizer, augment))
    return item


def episode_path(root, row):
    return Path(root) / row["task"] / "arx_x5" / "data" / row["episode"]


def prepare(root: str | Path, index: str | Path) -> None:
    """Validate the demonstrations and write a portable index of training windows."""
    if Path(index).exists():
        raise FileExistsError(f"Choose a new index path. {index} already exists")
    episodes = []
    cores = []
    for task in sorted(RECIPE["task_weights"]):
        files = sorted((Path(root) / task / "arx_x5" / "data").glob("*.hdf5"))
        if len(files) != 100:
            raise ValueError(f"{task} has {len(files)} episodes, expected 100")
        for p in files:
            with h5py.File(p, "r") as f:
                if "alignment/action_valid" in f or f.attrs.get("external_video_format"):
                    raise ValueError("This recipe expects original, embedded RGB episodes")
                states, actions = read_ee_arrays(f)
                if len(states) != len(f["vision/cam_head/colors"]):
                    raise ValueError(f"Clock mismatch in {p.name}")
                core, _ = gripper_core(actions[:, [9, 19]])
                episodes.append((task, p.name, len(core)))
                cores.append(core)
        print(task, len(files), flush=True)
    with open(index, "xb") as f:
        np.savez_compressed(f, episodes=np.asarray(episodes), core=np.concatenate(cores))


class RoboDojo(Dataset):
    def __init__(self, root, index, *, augment=True):
        self.root = Path(root)
        self.augment = augment
        self.normalizer = Normalizer()
        with np.load(index, allow_pickle=False) as z:
            self.rows = [dict(task=t, episode=e, windows=int(n)) for t, e, n in z["episodes"]]
            if any(
                Path(row["episode"]).name != row["episode"]
                or not row["episode"].endswith(".hdf5")
                or row["task"] not in RECIPE["task_weights"]
                for row in self.rows
            ):
                raise ValueError("Invalid episode entry")
            offsets = np.cumsum([0] + [r["windows"] for r in self.rows])
            self.index = CoreIndex(self.rows, offsets, z["core"])

    def __len__(self):
        return int(self.index.offsets[-1])

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = bisect_right(self.index.offsets, index) - 1
        row = self.rows[i]
        with h5py.File(episode_path(self.root, row), "r") as f:
            if len(f["state/left_ee_poses"]) != row["windows"] + 1:
                raise ValueError("Episode differs from the sampling index")
            return sample(f, int(index - self.index.offsets[i]), self.normalizer, augment=self.augment)


def main():
    parser = argparse.ArgumentParser(description="Index the RoboDojo ARX X5 demonstrations.")
    parser.add_argument(
        "--root", type=Path, required=True, help="Directory containing the 35 task folders"
    )
    parser.add_argument("--index", type=Path, required=True, help="New NPZ file to write")
    args = parser.parse_args()
    try:
        prepare(args.root, args.index)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
