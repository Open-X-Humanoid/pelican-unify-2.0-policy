"""Pelican server adapter for the XPolicyLab policy interface."""

import os
from pathlib import Path

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.action_chunks import validate_action_chunk
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_batch_size, get_robot_action_dim_info

from pelican.model import load
from pelican.policy import Policy


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        if (model_cfg["bench_name"], model_cfg["env_cfg_type"], model_cfg["action_type"]) != (
            "RoboDojo",
            "arx_x5",
            "ee",
        ):
            raise ValueError("Use RoboDojo with arx_x5 and action_type=ee")
        self.model_cfg = self.deploy_cfg = dict(model_cfg)
        self.action_type = "ee"
        self.robot_action_dim_info = get_robot_action_dim_info("arx_x5")
        self.batch_size = get_batch_size("arx_x5")
        if self.batch_size != 1 or model_cfg.get("eval_batch", False):
            raise ValueError("Set num_envs=1 and eval_batch=false")
        if int(model_cfg.get("denoise_steps", 10)) != 10 or float(model_cfg.get("guidance", 1.0)) != 1.0:
            raise ValueError("Use ten denoising steps with guidance=1")
        root = Path(os.environ["PELICAN_ROOT"])
        self.checkpoint = resolve_checkpoint_root(
            model_cfg, root, policy_dir=Path(__file__).resolve().parent
        )
        self.policy = Policy(
            load(self.checkpoint, root / "assets"), seed=int(model_cfg.get("seed") or 0)
        )

    def update_obs(self, obs):
        self.policy.update_obs(obs)

    def get_action(self):
        chunk = self.policy.get_action()
        validate_action_chunk(chunk, self)
        return chunk

    def reset(self):
        self.policy.reset()

    def update_obs_batch(self, obs_list):
        if len(obs_list) != 1:
            raise ValueError("Expected a single observation")
        self.update_obs(obs_list[0])

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is not None:
            if len(env_idx_list) == 0:
                return []
            if list(env_idx_list) != [0]:
                raise ValueError("Single environment only")
        return [self.get_action()]
