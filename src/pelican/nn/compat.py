"""Runtime compatibility for the pinned Cosmos framework."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def ensure_cosmos_python_compat() -> None:
    """Backfill typing.override on Python 3.10/3.11.

    The pinned framework declares Python >=3.10 but imports this Python 3.12
    symbol directly in its inference modules.
    """
    import typing

    if not hasattr(typing, "override"):
        from typing_extensions import override

        typing.override = override  # type: ignore[attr-defined]


@contextmanager
def bundled_cosmos_processor(checkpoint_dir: str | Path) -> Iterator[bool]:
    """Temporarily resolve Cosmos processor repositories from a local snapshot."""
    checkpoint_dir = Path(checkpoint_dir).expanduser().resolve()
    edge_bundle = (checkpoint_dir / "processor_config.json").is_file()
    nano_bundle = (checkpoint_dir / "tokenizer_config.json").is_file() and (
        checkpoint_dir / "preprocessor_config.json"
    ).is_file()
    if not checkpoint_dir.is_dir() or not (edge_bundle or nano_bundle):
        yield False
        return

    from cosmos_framework.data.generator import processors

    original = processors.build_processor_lazy
    from cosmos_framework.configs.base.defaults import reasoner

    original_download = reasoner.download_tokenizer_files

    def local_tokenizer(model_name, config_variant):
        if nano_bundle and ("Qwen3-VL" in model_name or "Cosmos3-Nano" in model_name):
            local = checkpoint_dir / "text_tokenizer"
            return str(local if (local / "tokenizer_config.json").is_file() else checkpoint_dir)
        return original_download(model_name, config_variant)

    def build_processor_lazy(
        *args,
        repository=None,
        revision=None,
        subdir="",
        **kwargs,
    ):
        if repository is not None:
            processor_dir = checkpoint_dir / subdir if subdir else checkpoint_dir
            if processor_dir.is_dir():
                return processors.build_processor(str(processor_dir), **kwargs)
        if nano_bundle and args and ("Qwen3-VL" in str(args[0]) or "Cosmos3-Nano" in str(args[0])):
            return processors.build_processor(str(checkpoint_dir), **kwargs)
        return original(
            *args,
            repository=repository,
            revision=revision,
            subdir=subdir,
            **kwargs,
        )

    processors.build_processor_lazy = build_processor_lazy
    reasoner.download_tokenizer_files = local_tokenizer
    try:
        yield True
    finally:
        processors.build_processor_lazy = original
        reasoner.download_tokenizer_files = original_download


@contextmanager
def vae_safetensors() -> Iterator[None]:
    """Let the Cosmos VAE reader load the release's tensor-only weights during construction."""
    from cosmos_framework.utils.easy_io.handlers import BaseFileHandler, file_handlers
    from safetensors.torch import load

    class SafeTensorReader(BaseFileHandler):
        str_like = False

        def load_from_fileobj(self, file, *, map_location="cpu"):
            tensors = load(file.read())
            return {key: value.to(map_location) for key, value in tensors.items()}

        def dump_to_fileobj(self, obj, file, **kwargs):
            raise NotImplementedError

        def dump_to_str(self, obj, **kwargs):
            raise NotImplementedError

    previous = file_handlers.get("safetensors")
    file_handlers["safetensors"] = SafeTensorReader()
    try:
        yield
    finally:
        if previous is None:
            file_handlers.pop("safetensors", None)
        else:
            file_handlers["safetensors"] = previous
