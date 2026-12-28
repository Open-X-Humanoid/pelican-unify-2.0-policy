# Installation and model downloads

Clone the repository and run the commands from its root. Training and inference use Linux x86-64, Python 3.11 and an NVIDIA GPU. Keep the simulator in a separate environment.

```bash
git clone https://github.com/Open-X-Humanoid/pelican-unify-2.0-policy.git
cd pelican-unify-2.0-policy
```

## 1. Install the policy

If the CPU environment is active, run `deactivate` first. Use a fresh environment when upgrading from a version that bundled Cosmos. The CPU example and tests can run without Cosmos.

```bash
python3.11 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install -r configs/requirements-gpu.txt
python -m pip install --no-deps -r configs/requirements-cosmos.txt .
python -c 'import cosmos_framework, torch; print(torch.__version__, torch.cuda.is_available())'
```

Check that the last command prints `True` for CUDA availability. The [GPU requirements](../configs/requirements-gpu.txt) pin PyTorch 2.10.0+cu128, Torchvision 0.25.0+cu128 and Transformers at revision `1825a374b9a3c2a509221c4cab7f661cb36a8b66`.

The [Cosmos requirement](../configs/requirements-cosmos.txt) pins an upstream source archive. The second install uses `--no-deps` to preserve the tested Transformers and Diffusers versions. Cosmos declares different versions for its full framework, so `pip check` can report conflicts in this GPU environment. Run the [one-batch check](training.md#one-batch-check) to verify the training path.

## 2. Download the model

Request access on the [Hugging Face model page](https://huggingface.co/X-Humanoid/Pelican-Unify-2.0-Policy). After approval, sign in with the same account. Choose the model for your workflow.

| Workflow | `PELICAN_MODEL` | What to download |
|---|---|---|
| [Post-training](training.md) | `Base` | Initial weights and shared assets |
| [Evaluation](evaluation.md) | `RoboDojo` | Trained weights, [results](results/README.md) and shared assets |

The commands below download the base model. For evaluation set `PELICAN_MODEL=RoboDojo` before running `hf download`. Keep the model snapshot separate from the repository's `assets/` directory, which contains website media.

```bash
hf auth login
export PELICAN_ROOT="$PWD/pelican-weights"
export PELICAN_MODEL=Base
hf download X-Humanoid/Pelican-Unify-2.0-Policy \
  --revision 87028742532c2772186b404e3b81bed24f088853 \
  --include "assets/*" --include "$PELICAN_MODEL/*" --include "release.json" \
  --local-dir "$PELICAN_ROOT"
```

Allow about 28.3 GiB for one model with assets or 55.3 GiB for both. To get both, repeat the download with the other model name and the same root. Each model includes eight indexed Safetensors shards. The snapshot supplies all model files needed at runtime.

## 3. Verify the files

```bash
pelican-verify "$PELICAN_ROOT/assets" "$PELICAN_ROOT/$PELICAN_MODEL"
```

This checks the model and shared files against the [published checksums](../src/pelican/release.json). For your own training snapshots, use `pelican-verify --local runs/dojo/step-01500/model`.

Continue with [data preparation](training.md#data) or [one evaluation task](evaluation.md#one-task).

## CPU example

To exercise the interface on synthetic observations, run the following in a separate shell from the repository root. The [example](../examples/policy_loop.py) holds both arms still and checks two chunks of 32 commands each. It requires no model weights, demonstrations or simulator.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
python examples/policy_loop.py
```

## Reference environment

The original GPU checks used two versions newer than the resolver-compatible pins. To match those checks, apply the overrides below in the isolated policy environment. They differ from the dependency versions declared by PyTorch and OpenCV. The recorded runs used NumPy 1.26.4.

```bash
python -m pip install --no-deps nvidia-cudnn-cu12==9.20.0.48 opencv-python-headless==4.12.0.88
```

If the host loads a different cuBLAS before the environment's cuBLAS 12.8.4.1, select the environment's libraries before starting Python.

```bash
lib=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"] + "/nvidia/cublas/lib")')
export LD_PRELOAD="$lib/libcublasLt.so.12:$lib/libcublas.so.12"
```
