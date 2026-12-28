# Contributing to Pelican-Unify

## Development setup

Use Python 3.11 and run the following commands from the repository root. The CPU environment is enough for the unit tests, the policy example and the two-process recovery test.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
```

Run the same checks as [CI](../.github/workflows/checks.yml) before opening a pull request.

```bash
ruff check src tests examples
ruff format --check src tests examples
bash -n examples/xpolicylab/eval.sh
pelican-prepare --help
pelican-verify --help
pelican-train --help
python examples/policy_loop.py
python -m pytest -q
```

The [XPolicyLab integration test](../tests/test_xpolicylab.py) skips when XPolicyLab is absent. To run it, install the benchmark dependencies and add the directory containing `XPolicyLab/` and `env_cfg/` to `PYTHONPATH`. This test uses a deterministic predictor. The [VAE reader test](../tests/test_runtime.py) runs when the GPU dependencies are installed. See [validation](validation.md) for checks requiring actual weights.

## Where to make changes

| Area | Entry points | Tests |
|---|---|---|
| Observations and commands | [Policy](../src/pelican/policy.py), [actions](../src/pelican/actions.py), [vision](../src/pelican/vision.py), [history](../src/pelican/history.py) | [Processing](../tests/test_processing.py) |
| Model construction and inference | [Loader](../src/pelican/model.py), [neural network](../src/pelican/nn/), [checkpoints](../src/pelican/checkpoint.py) | [Model I/O](../tests/test_training.py) |
| Demonstrations and sampling | [Dataset](../src/pelican/data.py), [sampler](../src/pelican/sampling.py) | [Sampling](../tests/test_training.py) |
| Training and recovery | [Trainer](../src/pelican/train.py), [optimizer](../src/pelican/optim.py), [recipes](../configs/) | [Distributed recovery](../tests/test_distributed.py), [CLI](../tests/test_cli.py) |
| Simulator integration | [XPolicyLab integration](../examples/xpolicylab/) | [XPolicyLab](../tests/test_xpolicylab.py) |
| Benchmark reporting | [Results](results/) | [Metrics](../tests/test_metrics.py) |

Keep the adapter focused on the simulator interface. Put shared observation processing and action decoding in `src/pelican/` so training and evaluation use the same transforms. Keep Cosmos imports inside the GPU code path. When changing the [Cosmos revision](../configs/requirements-cosmos.txt), check the [recorded inputs](validation.md) and update the [third-party notices](licenses/README.md).

## Submitting changes

Describe the behavior you changed and how to reproduce it. Include a regression test for a bug fix. State which checks you ran and which inputs or hardware they required.

For benchmark updates, include the model identifier, task counts, seed coverage and scoring revision. Keep partial runs separate from completed results. Publish aggregate JSON and Markdown only. Exclude model weights, optimizer files, demonstrations, credentials and machine-specific paths.
