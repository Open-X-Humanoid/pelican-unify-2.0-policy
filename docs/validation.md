# Release validation

The release was checked against recorded RoboDojo inputs and the original model runtime. Tests used local copies of the exported models. The [reported results](results/README.md) come from the original RoboDojo Verified run with the final post-training checkpoint.

| Check | Result |
|---|---|
| Weight conversion | 1,146 named tensors per model. Shapes, dtypes, finite values and raw bytes checked after export. Eight shards per model. |
| Training dataset | 3,500 episodes. All 1,856,102 window positions and gripper event masks matched the reference index. |
| Data processing | 28 fields matched exactly on each of seven unaugmented windows, including history and suffix padding. |
| Base | The installed wheel ran the [one-batch check](training.md#one-batch-check) on one A800 using the base weights and a RoboDojo sample. The loss was finite. |
| RoboDojo | At seed 42, all three windows, including one with 128 previous steps, matched the original normalized 32 × 20 action tensors exactly. |
| Observation replay | Replaying recorded observations from three tasks produced 10 identical action chunks, including all 320 decoded dual-arm commands. The simulator did not feed back the predicted actions. |
| Training objective | The same one-example forward pass in both runtimes produced loss 0.0139377844 at seed 42. The new implementation completed backward with finite gradients and a frozen vision-language backbone. |
| Distributed recovery | A small two-process CPU test recovered the model, FP32 master parameters and optimizer state. The next update matched uninterrupted training. |

These checks do not cover a fresh 96-GPU training run or a fresh 6,300-episode simulation with the reorganized package. The released policy is intended for simulation. Hardware deployment has not been validated.

## Training comparison

We compared the original training model and the exported Base model on one A800 with PyTorch 2.10. Both runs used the same unaugmented input, a batch size of one and iteration 1. Only the backward pass used deterministic algorithms. The table reports the loss and the gradient norm before clipping.

| Window index | Noise seed | Loss | Gradient norm | Byte-identical gradients |
|---|---|---|---|---|
| 128 | 3444837047 | 0.0476409905 | 0.4319451451 | 525 / 525 |
| 952905 | 3329053876 | 0.0065710610 | 0.0917695314 | 525 / 525 |

We compared the SHA-256 digest of each named gradient tensor. Repeating the first window also gave identical gradients within each implementation. The historical run used the default backward kernels, which can vary between runs. These checks establish agreement under the [comparison settings](training.md#reproducibility).

We also checked the first three batches from rank 0 with two workers, eight windows per batch and augmentation enabled. All 28 shared fields matched in each batch. The learning rates passed to AdamW matched the original scheduler at every update in the reference recipe.

## Cosmos compatibility

We compared the [upstream runtime](../configs/requirements-cosmos.txt) with the original evaluation outputs on an A800. At seed 42, all three recorded windows produced identical 32 × 20 action tensors. The maximum absolute difference was zero. The reference training example also reproduced the loss of 0.0139377844. These comparisons cover the recorded inputs only.

## Running the tests

Follow the [development setup](CONTRIBUTING.md#development-setup) for CPU tests and the optional XPolicyLab integration test. The integration test uses a deterministic predictor. The full model checks above require the GPU environment, model files and RoboDojo data.
