"""Integration with a separate XPolicyLab installation, without starting Isaac Sim."""

from types import SimpleNamespace

import numpy as np
import pytest


def test_xpolicylab(monkeypatch, tmp_path):
    pytest.importorskip("XPolicyLab")
    from examples.xpolicylab import deploy, model

    root = tmp_path / "RoboDojo"
    root.mkdir()
    monkeypatch.setenv("PELICAN_ROOT", str(tmp_path))

    class Predictor:
        def predict(self, batch, *, seed, steps):
            assert seed == 2 + int(batch["history_chunk_mask"].sum())
            return batch["ee_state"][:, None, :].repeat(1, 32, 1)

    monkeypatch.setattr(model, "load", lambda *args: Predictor())
    server = model.Model(
        dict(bench_name="RoboDojo", action_type="ee", env_cfg_type="arx_x5", seed=2, ckpt_name=root.name)
    )
    assert server.checkpoint == root
    observations = []
    state = {}
    for side in ("left", "right"):
        state[side + "_ee_pose"] = [0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0]
        state[side + "_ee_joint_state"] = [0.5]
        state[side + "_arm_joint_state"] = [0.0] * 6
    frames = dict.fromkeys(
        ["cam_head", "cam_left_wrist", "cam_right_wrist"], np.zeros((480, 640, 3), np.uint8)
    )

    def rpc(func_name, **kw):
        if func_name == "update_obs":
            observations.append(kw["obs"]["_step"])
        return getattr(server, func_name)(**kw)

    actions = []
    env = SimpleNamespace(
        robot_action_dim_info=server.robot_action_dim_info,
        is_episode_end=lambda: len(actions) >= 33,
        get_obs=lambda: dict(vision=frames, state=state, instructions=["move"]),
        take_action=actions.append,
    )
    deploy.eval_one_episode(env, SimpleNamespace(call=rpc))
    assert observations == list(range(33))
    assert len(actions) == 33 and server.policy.t == -1
