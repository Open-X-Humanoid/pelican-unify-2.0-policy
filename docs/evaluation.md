# Closed-loop evaluation

[Install the GPU package](installation.md) and verify the policy snapshot first. Choose the [XPolicyLab adapter](#one-task) for a RoboDojo rollout or the [Python API](#python-api) for a simulator you already control.

## One task

The [Unify adapter](../examples/xpolicylab/) targets [XPolicyLab at 440b7ad](https://github.com/enjoy4/xpliocylab-pelican-unify/tree/440b7aded6ac858a21f1f4dae3e09e7e624c0105). The policy server uses the GPU environment. The client needs a separate [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) environment configured for Verified evaluation.

### Install the adapter once

Use a working copy of the benchmark containing `XPolicyLab/` and `env_cfg/`. From this repository, set the paths and environment name below. Use absolute paths because the launcher changes directories.

```bash
export BENCH_COPY=/path/to/benchmark-copy
export PELICAN_ROOT=/path/to/release
export POLICY_PYTHON="$PWD/.venv-gpu/bin/python"
export SIM_ENV=robodojo
```

XPolicyLab loads the policy from `XPolicyLab/policy/Unify/`. Copy [examples/xpolicylab/](../examples/xpolicylab/) to that location before running the launcher. The command backs up an existing adapter and stops if the backup already exists.

```bash
(
  set -eu
  target="$BENCH_COPY/XPolicyLab/policy/Unify"
  if [ -e "$target" ]; then
    test ! -e "$BENCH_COPY/Unify.original"
    mv "$target" "$BENCH_COPY/Unify.original"
  fi
  cp -R examples/xpolicylab "$target"
)
```

### Run a rollout

Set `scene.num_envs` to `1` in the simulator configuration selected by `env_cfg/arx_x5.yml`. The [adapter configuration](../examples/xpolicylab/deploy.yml) sets `eval_batch` to `false`.

```bash
(
  cd "$BENCH_COPY" || exit 1
  bash XPolicyLab/policy/Unify/eval.sh RoboDojo stack_bowls RoboDojo arx_x5 ee 0 0 1 \
    "$POLICY_PYTHON" "$SIM_ENV"
)
```

This runs `stack_bowls` with seed 0, the policy on GPU 0 and the simulator on GPU 1. Change those last three numbers to select a different seed or GPU assignment. To evaluate another snapshot, replace the model directory name.

## Python API

Initialize one policy per worker. The following function accepts an environment that implements the RoboDojo observation and action methods.

```python
import os
from pathlib import Path

from pelican.model import load
from pelican.policy import Policy

root = Path(os.environ["PELICAN_ROOT"])
policy = Policy(load(root / "RoboDojo", root / "assets"), seed=0)


def run_episode(env):
    policy.reset()
    if env.is_episode_end():
        return
    policy.update_obs(env.get_obs())
    while True:
        for command in policy.get_action():
            env.take_action(command)
            if env.is_episode_end():
                return
            policy.update_obs(env.get_obs())
```

Call `run_episode(env)` after the simulator starts an episode. Feed the policy one measured observation per tick, including the initial observation. Only request a new chunk after the previous 32 commands have been executed. End the loop immediately if the episode finishes mid-chunk.

### Observation and command format

| Observation field | Shape or type | Meaning |
|---|---|---|
| `instruction` | Nonempty string | Language instruction |
| `vision` | Three RGB arrays | `cam_head`, `cam_left_wrist` and `cam_right_wrist`, each 480 × 640 × 3, uint8 |
| `state.{side}_arm_joint_state` | 6 values | Measured arm joint positions |
| `state.{side}_ee_pose` | 7 values | World-frame link-6 XYZ in metres followed by the WXYZ quaternion |
| `state.{side}_ee_joint_state` | 1 value | Gripper position in [0, 1] |

Replace `{side}` with `left` and `right`. The policy uses ten UniPC denoising steps at guidance 1. Each command contains the two pose fields and two gripper fields in the same units. Measured states and past commands are tracked separately.

## Protocol

For full results, use the benchmark's task registry and seeds 0, 1 and 2. Each task has 50 episodes per seed. The 12 Generalization tasks split these evenly between base and random layouts. The other 30 tasks use 50 layouts each. The run therefore contains 6,300 episodes across 126 task-seed pairs. Use the simulator's [native summarizer](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/scripts/internal/summarize_result.py). The example above runs one task and seed. The [full results](results/README.md) list all tasks and dimensions.
