# RoboDojo post-training

Start with the [GPU installation](installation.md) and [download the base model](installation.md#2-download-the-model) with `PELICAN_MODEL=Base`. Set `PELICAN_ROOT` to the snapshot containing `assets/` and `Base/`. Run the commands from the repository root.

## Data

Use the original RoboDojo ARX X5 demonstrations. The 35 training tasks contain 100 HDF5 episodes each. Set `ROBODOJO_DATA` to the directory containing the task folders. Choose a new path for the index.

```text
<dataset>/<task>/arx_x5/data/episode_0000000.hdf5
```

Each episode includes `instruction`, RGB JPEG frames at `vision/{cam_head,cam_left_wrist,cam_right_wrist}/colors`, and aligned `state` and `action` groups. The state uses left and right arm joint states, link-6 poses and gripper positions. Command labels come from the recorded EE poses and gripper states. Poses use XYZ in metres and WXYZ quaternions.

```bash
export ROBODOJO_DATA=/path/to/RoboDojo
export INDEX="$PWD/windows.npz"
pelican-prepare --root "$ROBODOJO_DATA" --index "$INDEX"
```

The reference set produces 1,856,102 start positions. A window at time `t` uses the current measured state and commands `[t, t+32)`. The last row has no next step. Short suffixes repeat the final valid command and frame under a loss mask. Nine video frames use offsets 0, 4, …, 32. The two arms use separate base frames, continuous 6D rotation, and grippers mapped from [0, 1] to [−1, 1]. The [statistics](../src/pelican/stats.json) are specific to these demonstrations.

[Task weights](../src/pelican/sampling.py) assign 23 tasks a weight of three and 12 a weight of one. Sampling favors sustained gripper transitions within an episode and preserves the sampling mass of padded starts. Event detection only affects training window selection. Both training and deployment use up to 48 completed chunks, a start image and a four-frame history storyboard. Training adds shared color jitter, history dropout, truncation and command noise.

## One-batch check

Use the [single-example configuration](../configs/smoke.toml) to run one forward pass on a single CUDA GPU. This checks that the data, weights and loss work together before starting a distributed run.

```bash
pelican-train --forward-only --config configs/smoke.toml \
  --root "$ROBODOJO_DATA" --index "$INDEX" \
  --assets "$PELICAN_ROOT/assets" --base "$PELICAN_ROOT/Base"
```

A successful check prints `forward loss` and a finite number. It skips optimizer allocation and checkpoint writes.

## Reference recipe

The [configuration](../configs/robodojo.toml) uses 96 NVIDIA A800 GPUs, 8 examples per GPU and one microbatch per update. The resulting 768-example global batch gives 28,800,000 draws over 37,500 optimizer updates. Training freezes the vision-language backbone and updates the projection, history, video transformer and action modules. The joint video and action objective uses a shared noise time with a normalized bell-shaped weight on action loss.

AdamW uses FP32 master parameters partitioned across the replicas, β values of 0.9 and 0.95, weight decay 0.01 and gradient clipping at 1.0. The learning rate follows the consumed example count. It warms up over 144,000 examples to 1e-4, decays to 3e-7 by update 30,000, then reaches 1e-7 at update 37,500. The [schedule](../src/pelican/config.py) linearly interpolates the learning rate between the original 1,152-example sampling intervals.

Run the following on each of 12 eight-GPU hosts. Use the same new output path on a shared filesystem. Set `NODE_RANK` to a unique integer from 0 to 11. Set `MASTER_ADDR` and `MASTER_PORT` to the first host and its rendezvous port. Every process needs access to the same dataset, index, assets and checkpoint.

```bash
torchrun --nnodes=12 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" -m pelican.train \
  --config configs/robodojo.toml --root "$ROBODOJO_DATA" --index "$INDEX" \
  --assets "$PELICAN_ROOT/assets" --base "$PELICAN_ROOT/Base" --out runs/dojo
```

For another topology, set `batch_per_rank` and `updates` together. Keep the total number of draws within the supported stream. The optimizer partitions its state across ranks. Single-GPU memory requirements for a full update are much higher than those for a forward pass.

## Reproducibility

The reference run initializes Cosmos first and then seeds model construction with 42. Loading the exported weights consumes a different number of random draws. To reproduce the original augmentations, the [sampling recipe](../src/pelican/sampling.py) records the original DataLoader base seed, `4020590655028578921`. Each of the two workers adds its worker ID to this seed on every rank. This controls color jitter, anchor selection and history augmentation. Each rank reads different windows. The training loop seeds model noise separately using the recipe seed, update and rank.

The trainer requests deterministic algorithms during backpropagation. It restores the previous PyTorch setting before the next forward pass because the flow schedule checks that setting when drawing noise. The training CLI sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` if unset. Deterministic kernels can be slower and an unsupported operation raises an error. The [validation results](validation.md) describe the single-GPU comparison and its limits.

## Recovery

Every 1,500 steps the trainer writes `step-NNNNN/model/`, `run.json` and separate rank-local optimizer states. Allow space for each snapshot. To recover, replace `--base "$PELICAN_ROOT/Base"` with `--resume runs/dojo/step-01500` and keep the configuration, world size and index unchanged. This restores model values, master weights, moments, sample positions and learning rate. Worker-side random augmentation can differ after a restart. Keep optimizer files local. Only the model subdirectory is needed for inference.
