"""One model factory for training, offline checks and XPolicyLab."""

import os
import random
from pathlib import Path

import numpy as np
import torch

from .checkpoint import restore
from .nn.compat import ensure_cosmos_python_compat


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load(checkpoint: str | Path, assets: str | Path, *, training: bool = False, training_seed: int = 42):
    """Load a CUDA model from an indexed checkpoint and the shared assets directory.

    Initialize once per worker. Inference runs in evaluation mode by default.
    Training keeps the vision-language backbone frozen.
    """
    os.environ.update(
        COSMOS_RUNTIME_ATTENTION_MODE="dense",
        COSMOS_ALLOW_TRAIN_DENSE_SINGLE_SAMPLE="1",
        COSMOS_DOMAIN_LINEAR_PRECISION="fp32",
        QWEN35_FORCE_TORCH_FALLBACK="1",
    )
    ensure_cosmos_python_compat()
    try:
        from cosmos_framework.inference.common.init import init_script
    except ModuleNotFoundError as error:
        if error.name != "cosmos_framework":
            raise
        raise ModuleNotFoundError(
            "Loading the trained policy requires NVIDIA Cosmos. Follow docs/installation.md "
            "to install the pinned GPU runtime."
        ) from error

    # Cosmos resets the RNG and changes the calling thread's autograd mode.
    with torch.set_grad_enabled(training):
        init_script(training=training)
        from .nn.runtime import build

        if training:
            seed_all(training_seed)
        model = restore(build(Path(assets).resolve()), checkpoint)
    model.cosmos.net.pf8b_weights_loaded = True
    model.train(training)
    model.conditioner.backbone.eval()
    return model
