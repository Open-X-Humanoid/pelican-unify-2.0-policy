"""Maintain one observation per executed command, including partially completed chunks."""

from copy import deepcopy
from types import SimpleNamespace
from uuid import uuid4

from XPolicyLab.utils.action_chunks import validate_action_chunk


def eval_one_episode(TASK_ENV, model_client):
    env = TASK_ENV
    if getattr(env, "action_type", None) not in (None, "ee"):
        raise ValueError("Expected absolute EE actions")
    contract = SimpleNamespace(action_type="ee", robot_action_dim_info=env.robot_action_dim_info)
    call = model_client.call
    episode = uuid4().hex
    step = 0
    call(func_name="reset")
    try:
        while not env.is_episode_end():
            obs = dict(env.get_obs(), _episode=episode, _step=step, _time_ns=40_000_000 * step)
            call(func_name="update_obs", obs=obs)
            if step % 32 == 0:
                chunk = call(func_name="get_action")
                if not isinstance(chunk, list) or len(chunk) != 32:
                    raise ValueError("Expected a complete 32-step plan")
                validate_action_chunk(chunk, contract)
            env.take_action(deepcopy(chunk[step % 32]))
            step += 1
    finally:
        call(func_name="reset")


def eval_one_episode_batch(TASK_ENV, model_client):
    raise ValueError("Use eval_batch=false")
