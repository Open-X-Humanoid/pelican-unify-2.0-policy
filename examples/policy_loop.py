"""Exercise the RoboDojo observation and action interface on CPU with synthetic data."""

import numpy as np
import torch

from pelican.policy import Policy


class HoldPosition:
    """Stand in for the learned model by repeating the observed pose for one chunk."""

    def predict(self, batch, *, seed, steps):
        return batch["ee_state"][:, None, :].repeat(1, 32, 1)


def observation():
    """Construct a stationary scene with two arms, three cameras and a task instruction."""
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    state = {}
    for arm, x in (("left", -0.2), ("right", 0.2)):
        state[f"{arm}_arm_joint_state"] = np.zeros(6)
        state[f"{arm}_ee_pose"] = [x, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0]
        state[f"{arm}_ee_joint_state"] = [0.5]

    return {
        "instruction": "Hold both grippers still.",
        "vision": {"cam_head": rgb, "cam_left_wrist": rgb, "cam_right_wrist": rgb},
        "state": state,
    }


def main():
    torch.set_num_threads(1)
    policy = Policy(HoldPosition())
    obs = observation()
    policy.reset()
    policy.update_obs(obs)

    for chunk in range(2):
        commands = policy.get_action()
        for command in commands:
            # The scene stays still. A simulator would execute the command and return a new observation.
            for key, value in command.items():
                np.testing.assert_allclose(value, obs["state"][key], atol=1e-6)
            policy.update_obs(obs)
        print(f"Chunk {chunk + 1}: {len(commands)} commands checked")


if __name__ == "__main__":
    main()
