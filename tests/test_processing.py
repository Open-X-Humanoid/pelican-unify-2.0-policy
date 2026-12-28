import numpy as np
import pytest
import torch

from pelican.actions import Normalizer, decode_actions, native_to_ee20
from pelican.data import targets
from pelican.history import build_history, indices
from pelican.nn.temporal_loss_mask import latent_time_validity
from pelican.policy import Policy


def pose():
    return np.array([0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0], np.float32)


def test_absolute_actions_and_grippers():
    n = Normalizer()
    x = np.tile(np.r_[pose(), 0.0, pose(), 1.0], (32, 1))
    y = n.normalize(native_to_ee20(x))
    assert torch.equal(y[0, [9, 19]], torch.tensor([-1.0, 1.0]))
    np.testing.assert_allclose(decode_actions(y, n), x, atol=2e-6)
    y[:, [9, 19]] = torch.tensor([2.0, -2.0])
    assert decode_actions(y, n)[0, [7, 15]].tolist() == [1.0, 0.0]
    with pytest.raises(ValueError):
        n.normalize(torch.full((1, 20), torch.nan))


def test_tail_has_one_command():
    commands = np.arange(42)
    y, valid = targets(commands, 40)
    assert y.tolist() == [40] * 32 and valid.sum() == 1
    with pytest.raises(IndexError):
        targets(commands, 41)
    assert latent_time_validity((torch.arange(9) < 2)[None], anchor=2).tolist() == [
        [True, True, True, True, False]
    ]


def test_history_excludes_future():
    x = np.zeros((81, 20), np.float32)
    y = x.copy()
    hist = build_history(x, y, 64, Normalizer())
    y[64:] = np.nan
    x[65:] = np.nan
    second = build_history(x, y, 64, Normalizer())
    assert hist["history_chunk_mask"].sum() == 2
    assert not hist["history_chunks"][2:].any()
    for k, v in hist.items():
        torch.testing.assert_close(v, second[k])
    assert indices(256) == ([0, 192, 224, 256], [56, 156, 206, 231])


class Echo:
    def predict(self, batch, *, seed, steps):
        assert steps == 10
        assert seed == 5 + int(batch["history_chunk_mask"].sum())
        return batch["ee_state"][:, None, :].repeat(1, 32, 1)


def test_policy_clock_and_reset():
    p = Policy(Echo(), 5)
    rgb = np.zeros((480, 640, 3), np.uint8)
    state = {}
    for side in ("left", "right"):
        state[side + "_ee_pose"] = pose()
        state[side + "_ee_joint_state"] = [0.5]
        state[side + "_arm_joint_state"] = np.zeros(6)
    obs = dict(
        vision={c: rgb for c in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
        state=state,
        instruction="Move the block",
    )
    p.update_obs(dict(obs, _step=0))
    assert len(p.get_action()) == 32
    with pytest.raises(ValueError):
        p.get_action()
    with pytest.raises(ValueError):
        p.update_obs(dict(obs, _step=2))
    for i in range(1, 33):
        p.update_obs(dict(obs, _step=i))
    assert len(p.get_action()) == 32
    p.reset()
    assert p.t == -1 and not p.commands and not p.frames
