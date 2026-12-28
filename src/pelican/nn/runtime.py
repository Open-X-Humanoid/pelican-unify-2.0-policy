from __future__ import annotations

import logging
import os
import types
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..actions import EE_SLOTS
from ..vision import view_layout_scope
from .action_sequence import future_actions, state_prefix_loss
from .batch_adapter import BatchAdapter
from .compat import bundled_cosmos_processor, ensure_cosmos_python_compat, vae_safetensors
from .context import GeometryResidual
from .dit import install
from .memory_anchor import MemoryAnchorEmbedding, memory_anchor_latents
from .qwen35_conditioner import Qwen35CosmosConditioner
from .temporal_loss_mask import temporal_loss_masks
from .training_time import action_weighted_flow
from .video_loss_mask import masked_cosmos_video_loss

logger = logging.getLogger(__name__)


def _patch_cosmos_dense_single_sample_attention() -> bool:
    """Use dense attention for fixed local batch one on non-Hopper GPUs."""
    if os.environ.get("COSMOS_ALLOW_TRAIN_DENSE_SINGLE_SAMPLE", "0") != "1":
        return False

    from cosmos_framework.model.generator.mot import attention as attention_module

    if getattr(attention_module, "_unify_dense_single_sample_patched", False):
        return True
    original = attention_module._use_varlen

    def use_varlen(sample_offsets: torch.Tensor) -> bool:
        if sample_offsets.shape[0] == 2:
            return False
        return original(sample_offsets)

    attention_module._use_varlen = use_varlen
    attention_module._unify_dense_single_sample_patched = True
    return True


def _patch_cosmos_rotary_elementwise(model: nn.Module) -> int:
    """Avoid zero-stride batched GEMM in Edge/Nano default interleaved RoPE."""
    patched = 0
    for module in model.modules():
        if type(module).__name__ not in ("MultiModalRotaryEmbedding", "Qwen3VLTextRotaryEmbedding"):
            continue
        if getattr(module, "rope_type", "default") != "default" or getattr(
            module, "_keep_native_forward", False
        ):
            continue

        @torch.no_grad()
        def elementwise_forward(owner, x: torch.Tensor, position_ids: torch.Tensor):
            if position_ids.ndim == 2:
                position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
            with torch.autocast(device_type=x.device.type, enabled=False):
                frequencies = (
                    position_ids.float()[..., None]
                    * owner.inv_freq.to(device=x.device, dtype=torch.float32)[None, None, None, :]
                )
                frequencies = owner.apply_interleaved_mrope(frequencies, owner.mrope_section)
                embedding = torch.cat((frequencies, frequencies), dim=-1)
                cosine = embedding.cos() * owner.attention_scaling
                sine = embedding.sin() * owner.attention_scaling
            return cosine.to(dtype=x.dtype), sine.to(dtype=x.dtype)

        module.forward = types.MethodType(elementwise_forward, module)
        patched += 1
    return patched


def _patch_cosmos_linear_fp32(model: nn.Module) -> int:
    """Use FP32 GEMM for Cosmos linears while preserving activation dtype."""
    patched = 0
    for module in model.modules():
        if not isinstance(module, nn.Linear):
            continue

        def fp32_forward(owner, inputs: torch.Tensor):
            output_dtype = inputs.dtype
            bias = owner.bias.float() if owner.bias is not None else None
            output = F.linear(inputs.float(), owner.weight.float(), bias)
            return output.to(dtype=output_dtype)

        module.forward = types.MethodType(fp32_forward, module)
        patched += 1
    return patched


def _patch_cosmos_domain_linear_mm(model: nn.Module) -> int:
    """Avoid the BF16 grouped-mm kernel that is not usable on A800."""
    if os.environ.get("COSMOS_ALLOW_TRAIN_DENSE_SINGLE_SAMPLE", "0") != "1":
        return 0

    precision = os.environ.get("COSMOS_DOMAIN_LINEAR_PRECISION", "fp32")
    if precision not in {"fp32", "native", "rounded_fp32"}:
        raise ValueError("COSMOS_DOMAIN_LINEAR_PRECISION must be fp32, native or rounded_fp32")

    patched = 0
    for module in model.modules():
        if type(module).__name__ != "DomainAwareLinear":
            continue

        def fp32_mm_forward(owner, x: torch.Tensor, domain_id: torch.LongTensor):
            if x.numel() == 0:
                weight = owner.fc.weight[0].view(owner.input_size, owner.output_size)
                return x @ weight + owner.bias.weight[0]

            batch_size = domain_id.shape[0]
            weight = owner.fc(domain_id).view(batch_size, owner.input_size, owner.output_size)
            bias = owner.bias(domain_id).view(batch_size, owner.output_size)
            if precision == "rounded_fp32":
                # Emulate the original BF16 output boundary without BF16 GEMM.
                outputs = [
                    torch.mm(
                        sample.float().unsqueeze(0) if x.dim() == 2 else sample.float(),
                        sample_weight.float(),
                    ).to(dtype=x.dtype)
                    + sample_bias
                    for sample, sample_weight, sample_bias in zip(x, weight, bias)
                ]
                result = torch.stack(outputs)
                return result.squeeze(1) if x.dim() == 2 else result
            if precision == "native":
                # Match the original mm-output rounding before bias addition.
                # Individual mm avoids the grouped_mm kernel unavailable on A800.
                outputs = [
                    torch.mm(sample.unsqueeze(0) if x.dim() == 2 else sample, sample_weight)
                    + sample_bias
                    for sample, sample_weight, sample_bias in zip(x, weight, bias)
                ]
                result = torch.stack(outputs)
                return result.squeeze(1) if x.dim() == 2 else result
            if x.dim() == 2:
                outputs = [
                    torch.mm(sample.float().unsqueeze(0), sample_weight.float()).squeeze(0)
                    + sample_bias.float()
                    for sample, sample_weight, sample_bias in zip(x, weight, bias)
                ]
            else:
                outputs = [
                    torch.mm(sample.float(), sample_weight.float()) + sample_bias.float().unsqueeze(0)
                    for sample, sample_weight, sample_bias in zip(x, weight, bias)
                ]
            return torch.stack(outputs).to(dtype=x.dtype)

        module.forward = types.MethodType(fp32_mm_forward, module)
        patched += 1
    logger.info("Cosmos DomainLinear compatibility precision=%s modules=%d", precision, patched)
    return patched


class CosmosExternalTextHook:
    """Replace reserved dummy text embeddings with externally encoded tokens."""

    def __init__(self, net: nn.Module, condition_tokens: int) -> None:
        self.net = net
        self.condition_tokens = int(condition_tokens)
        self.active_tokens: torch.Tensor | None = None
        self.token_factory = None
        self.original = net._encode_text

        owner = self

        def _encode_text_with_external(net_self, packed_seq):
            soft = (
                owner.token_factory(packed_seq)
                if owner.token_factory is not None
                else owner.active_tokens
            )
            if soft is None:
                return owner.original(packed_seq)
            base = net_self.language_model.model.embed_tokens(packed_seq.text_ids)
            causal_lengths = [
                int(length)
                for length, mode in zip(packed_seq.split_lens, packed_seq.attn_modes)
                if mode == "causal"
            ]
            if len(causal_lengths) != soft.shape[0]:
                raise ValueError(
                    f"Cosmos packed {len(causal_lengths)} text spans for {soft.shape[0]} soft-token samples"
                )
            cursor = 0
            for sample_idx, split_len in enumerate(causal_lengths):
                extra = split_len - owner.condition_tokens
                # Cosmos adds EOS + start-of-generation and may prepend BOS.
                if extra not in (2, 3):
                    raise ValueError(
                        f"unexpected Cosmos text special-token count {extra}; split={split_len} "
                        f"condition={owner.condition_tokens}"
                    )
                bos = extra - 2
                start = cursor + bos
                base[start : start + owner.condition_tokens] = soft[sample_idx].to(base.dtype)
                cursor += split_len
            if cursor != base.shape[0]:
                raise ValueError(f"text packing cursor {cursor} != embedded token count {base.shape[0]}")
            packed = base.new_zeros((packed_seq.sequence_length, net_self.hidden_size))
            packed[packed_seq.text_indexes] = base
            return packed, base.dtype

        net._encode_text = types.MethodType(_encode_text_with_external, net)

    def set(self, tokens: torch.Tensor, token_factory=None) -> None:
        if tokens.ndim != 3 or tokens.shape[1] != self.condition_tokens:
            raise ValueError(
                f"soft tokens must be [B,{self.condition_tokens},D], got {tuple(tokens.shape)}"
            )
        self.active_tokens = tokens
        self.token_factory = token_factory

    def clear(self) -> None:
        self.active_tokens = None
        self.token_factory = None

    @contextmanager
    def reserve_inference_text_slots(self, cosmos_model: nn.Module, batch_size: int):
        """Make Cosmos inference use the same reserved text span as training."""
        original = cosmos_model._get_inference_text_tokens
        condition_tokens = self.condition_tokens

        def _reserved_tokens(model_self, data_batch, has_negative_prompt):
            del model_self, data_batch, has_negative_prompt
            conditional = [[0] * condition_tokens for _ in range(batch_size)]
            unconditional = [[0] * condition_tokens for _ in range(batch_size)]
            return conditional, unconditional

        cosmos_model._get_inference_text_tokens = types.MethodType(_reserved_tokens, cosmos_model)
        try:
            yield
        finally:
            cosmos_model._get_inference_text_tokens = original


@contextmanager
def memory_anchor_scope(model, local_batch):
    """Encode the anchor and storyboard for the current forward pass."""
    if not getattr(model.batch_adapter, "memory_anchor", False):
        yield None
        return
    device = next(model.cosmos.net.parameters()).device
    with memory_anchor_latents(
        model.cosmos, model.batch_adapter.anchor_video(local_batch, device), model.memory_anchor
    ) as state:
        yield state
    if not state.get("encoded"):
        raise RuntimeError("Cosmos did not encode the memory anchor")


def native_bf16_forward(owner, inputs):
    if owner.weight.dtype != torch.bfloat16:
        raise ValueError("BF16 computation requires BF16 parameter storage")
    bias = owner.bias.to(torch.bfloat16) if owner.bias is not None else None
    return F.linear(inputs.to(torch.bfloat16), owner.weight, bias).to(inputs.dtype)


class Pelican(nn.Module):
    def __init__(self, cosmos_model, qwen_path):
        super().__init__()
        self.cosmos = cosmos_model
        self.batch_adapter = BatchAdapter()
        _patch_cosmos_dense_single_sample_attention()
        _patch_cosmos_rotary_elementwise(cosmos_model)
        _patch_cosmos_linear_fp32(cosmos_model)
        _patch_cosmos_domain_linear_mm(cosmos_model)
        net = cosmos_model.net
        device = next(net.parameters()).device
        self.conditioner = Qwen35CosmosConditioner(
            model_path=str(qwen_path),
            output_dim=net.hidden_size,
            condition_tokens=256,
            token_layout="append_query_v1",
            state_dim=128,
            dtype=cosmos_model.precision,
            backbone_dtype=torch.float32,
            attn_implementation="sdpa",
            freeze_backbone=True,
            feature_layer=12,
            fusion_mode="action_query",
            action_query_tokens=16,
            state_injection="post",
            action_input="none",
            action_dim=64,
            image_mode="tshape",
            trainable_layers=0,
            chunk_history_tokens=48,
            chunk_history_dim=40,
            device=device,
        )
        self.conditioner.chunk_history.geometry_residual = GeometryResidual(
            self.conditioner.chunk_history.mlp
        )
        net.storyboard_prefix = True
        self.memory_anchor = MemoryAnchorEmbedding(net.latent_channel, device=device)
        self.memory_anchor.story_embed = nn.Parameter(torch.zeros_like(self.memory_anchor.embed))
        self.text_hook = CosmosExternalTextHook(net, self.batch_adapter.reserved_text_tokens)
        for module in self.cosmos.modules():
            if isinstance(module, nn.Linear) and module.weight.dtype == torch.bfloat16:
                module.forward = types.MethodType(native_bf16_forward, module)
        self.cosmos.requires_grad_(False)
        for module in (net.dit, net.action2llm, net.llm2action, net.action_modality_embed):
            module.requires_grad_(True)
        self.conditioner.backbone.requires_grad_(False)

    @contextmanager
    def condition(self, batch):
        inputs, features = self.batch_adapter.build(batch, self.cosmos)
        self.text_hook.set(self.conditioner(**features))
        try:
            with memory_anchor_scope(self, batch), view_layout_scope(self, batch):
                yield inputs
        finally:
            self.text_hook.clear()

    def forward(self, batch, iteration):
        with (
            self.condition(batch) as inputs,
            action_weighted_flow(self.cosmos),
            temporal_loss_masks(
                self.cosmos,
                batch["action_time_valid_mask"],
                batch["video_time_valid_mask"],
                video_normalization="valid_future",
                memory_anchor=2,
            ),
            state_prefix_loss(self.cosmos, "state_prefix33"),
            masked_cosmos_video_loss(self.cosmos, inputs["video_loss_spatial_mask"]),
        ):
            _, loss = self.cosmos.training_step(inputs, iteration=iteration)
        return loss

    @torch.inference_mode()
    def predict(self, batch, seed=0, steps=10):
        if steps < 1:
            raise ValueError("Expected a positive number of denoising steps")
        count = len(batch["prompts"])
        with (
            self.condition(batch) as inputs,
            self.text_hook.reserve_inference_text_slots(self.cosmos, count),
        ):
            outputs = self.cosmos.generate_samples_from_batch(
                inputs,
                guidance=1.0,
                seed=list(range(seed, seed + count)),
                num_steps=steps,
                has_negative_prompt=False,
            )
        return torch.stack([future_actions(x, "state_prefix33")[:, EE_SLOTS] for x in outputs["action"]])


def build(assets):
    ensure_cosmos_python_compat()
    from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
    from cosmos_framework.inference.model import Cosmos3OmniModel

    parallel = ParallelismConfig(
        data_parallel_shard_degree=1, data_parallel_replicate_degree=-1, enable_inference_mode=True
    )
    import attrs
    from cosmos_framework.inference.model import CompileConfig, QuantizationConfig

    config = Cosmos3OmniModel.config_class.from_pretrained(assets / "cosmos", local_files_only=True)
    config.model["config"]["tokenizer"]["vae_path"] = str(assets / "vae.safetensors")
    config.parallelism = attrs.asdict(parallel)
    config.compile = attrs.asdict(CompileConfig())
    config.quantization = attrs.asdict(QuantizationConfig())
    with bundled_cosmos_processor(assets / "cosmos"), vae_safetensors():
        cosmos = Cosmos3OmniModel(config).model
    cosmos._can_reuse_inference_text_kv = lambda *args, **kwargs: False
    install(cosmos.net)
    flow = cosmos.config.rectified_flow_training_config
    flow.loss_scale = flow.action_loss_weight = 1.0
    return Pelican(cosmos, assets / "qwen")
