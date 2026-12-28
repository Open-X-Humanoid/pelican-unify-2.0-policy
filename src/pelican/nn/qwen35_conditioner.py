"""Qwen3.5-2B visual-language conditioner for the Cosmos generator tower."""

from __future__ import annotations

import logging
import os
import sys
from types import MethodType
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _force_qwen35_torch_fallback() -> bool:
    """Opt into the PyTorch implementation of Qwen kernels."""
    if os.environ.get("QWEN35_FORCE_TORCH_FALLBACK", "0") != "1":
        return False
    import transformers.utils as transformer_utils
    from transformers.utils import import_utils

    # Set both the source functions and their re-exports before model import.
    for namespace in (import_utils, transformer_utils):
        namespace.is_causal_conv1d_available = lambda: False
        namespace.is_flash_linear_attention_available = lambda: False
    from transformers.models.qwen3_5 import modeling_qwen3_5

    # Also handle a model module imported earlier in this process.
    for name in (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
        "FusedRMSNormGated",
    ):
        setattr(modeling_qwen3_5, name, None)
    modeling_qwen3_5.is_fast_path_available = False
    logger.info("Qwen3.5 forced torch fallback: optional FLA and causal-conv1d disabled")
    return True


def _disable_unusable_causal_conv1d() -> bool:
    """Let Transformers use its torch fallback when the CUDA extension is stale."""
    from transformers.utils import import_utils

    if not import_utils.is_causal_conv1d_available():
        return False
    try:
        import causal_conv1d  # noqa: F401
    except (ImportError, OSError) as error:
        for name in list(sys.modules):
            if name == "causal_conv1d" or name.startswith("causal_conv1d."):
                sys.modules.pop(name, None)
        import_utils.is_causal_conv1d_available = lambda: False
        logger.warning(
            "Disabling incompatible causal-conv1d CUDA extension; using the "
            "Transformers torch fallback: %s",
            error,
        )
        return True
    return False


def _patch_vision_patch_embed_matmul(model: nn.Module) -> int:
    """Replace non-overlapping Conv3d patch embedding with exact matmul."""
    patched = 0
    for module in model.modules():
        if type(module).__name__ != "Qwen3_5VisionPatchEmbed":
            continue
        projection = getattr(module, "proj", None)
        if not isinstance(projection, nn.Conv3d):
            continue
        if tuple(projection.stride) != tuple(projection.kernel_size):
            continue

        def matmul_forward(hidden_states: torch.Tensor, owner=module) -> torch.Tensor:
            conv = owner.proj
            weight = conv.weight.view(conv.weight.shape[0], -1)
            inputs = hidden_states.reshape(-1, weight.shape[1]).to(conv.weight.dtype)
            if conv.bias is not None:
                return torch.addmm(conv.bias, inputs, weight.t())
            return inputs @ weight.t()

        module.forward = matmul_forward
        patched += 1
    return patched


def _patch_text_rotary_elementwise(model: nn.Module) -> int:
    """Compute default RoPE frequencies without the CUDA batched GEMM path."""
    patched = 0
    for module in model.modules():
        if type(module).__name__ != "Qwen3_5TextRotaryEmbedding":
            continue
        if getattr(module, "rope_type", "default") != "default":
            continue

        @torch.no_grad()
        def elementwise_forward(owner, x: torch.Tensor, position_ids: torch.Tensor):
            if position_ids.ndim == 2:
                position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
            with torch.autocast(device_type=x.device.type, enabled=False):
                frequencies = (
                    position_ids.float()[..., None] * owner.inv_freq.float()[None, None, None, :]
                )
                frequencies = owner.apply_interleaved_mrope(frequencies, owner.mrope_section)
                embedding = torch.cat((frequencies, frequencies), dim=-1)
                cosine = embedding.cos() * owner.attention_scaling
                sine = embedding.sin() * owner.attention_scaling
            return cosine.to(dtype=x.dtype), sine.to(dtype=x.dtype)

        module.forward = MethodType(elementwise_forward, module)
        patched += 1
    return patched


def _matmul_2d_batches(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Apply matmul per batch item without cuBLAS strided-batched GEMM."""
    if left.shape[:-2] != right.shape[:-2]:
        raise ValueError(f"batch shapes differ for safe matmul: {left.shape[:-2]} != {right.shape[:-2]}")
    left_flat = left.reshape(-1, left.shape[-2], left.shape[-1])
    right_flat = right.reshape(-1, right.shape[-2], right.shape[-1])
    output = torch.stack([left_flat[i] @ right_flat[i] for i in range(left_flat.shape[0])])
    return output.reshape(*left.shape[:-2], left.shape[-2], right.shape[-1])


def _torch_chunk_gated_delta_rule_safe(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = F.normalize(query, p=2, dim=-1, eps=1e-6)
        key = F.normalize(key, p=2, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        item.transpose(1, 2).contiguous().to(torch.float32) for item in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    query = query * (query.shape[-1] ** -0.5)

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        item.reshape(item.shape[0], item.shape[1], -1, chunk_size, item.shape[-1])
        for item in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device),
        diagonal=0,
    )

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -(_matmul_2d_batches(k_beta, key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for index in range(1, chunk_size):
        row = attn[..., index, :index].clone()
        sub = attn[..., :index, :index].clone()
        attn[..., index, :index] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = _matmul_2d_batches(attn, v_beta)
    k_cumdecay = _matmul_2d_batches(attn, k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(
            batch_size,
            num_heads,
            k_head_dim,
            v_head_dim,
            dtype=value.dtype,
            device=value.device,
        )
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)

    for index in range(total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, index], key[:, :, index], value[:, :, index]
        attn = _matmul_2d_batches(q_i, k_i.transpose(-1, -2)) * decay_mask[:, :, index]
        v_prime = _matmul_2d_batches(k_cumdecay[:, :, index], last_recurrent_state)
        v_new = v_i - v_prime
        attn_inter = _matmul_2d_batches(q_i * g[:, :, index, :, None].exp(), last_recurrent_state)
        core_attn_out[:, :, index] = attn_inter + _matmul_2d_batches(attn, v_new)
        recurrent_update = _matmul_2d_batches(
            (k_i * (g[:, :, index, -1, None] - g[:, :, index]).exp()[..., None]).transpose(-1, -2),
            v_new,
        )
        last_recurrent_state = (
            last_recurrent_state * g[:, :, index, -1, None, None].exp() + recurrent_update
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(
        core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def _patch_gated_delta_fallback(model: nn.Module) -> int:
    patched = 0
    for module in model.modules():
        if type(module).__name__ != "Qwen3_5GatedDeltaNet":
            continue
        implementation = getattr(module, "chunk_gated_delta_rule", None)
        if implementation is None or implementation.__name__ != "torch_chunk_gated_delta_rule":
            continue
        module.chunk_gated_delta_rule = _torch_chunk_gated_delta_rule_safe
        patched += 1
    return patched


def _repeat_kv(hidden_states: torch.Tensor, repeats: int) -> torch.Tensor:
    if repeats == 1:
        return hidden_states
    batch, heads, sequence, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, heads, repeats, sequence, head_dim)
    return hidden_states.reshape(batch, heads * repeats, sequence, head_dim)


def _eager_attention_forward_safe(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **_kwargs,
):
    key_states = _repeat_kv(key, module.num_key_value_groups)
    value_states = _repeat_kv(value, module.num_key_value_groups)
    attention = _matmul_2d_batches(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attention = attention + attention_mask
    attention = F.softmax(attention, dim=-1, dtype=torch.float32).to(query.dtype)
    attention = F.dropout(attention, p=dropout, training=module.training)
    output = _matmul_2d_batches(attention, value_states)
    return output.transpose(1, 2).contiguous(), attention


def _patch_full_attention_fallback(model: nn.Module) -> int:
    patched = 0
    patched_globals = False
    for module in model.modules():
        if type(module).__name__ != "Qwen3_5Attention":
            continue
        module.config._attn_implementation = "eager"
        if not patched_globals:
            module.forward.__func__.__globals__["eager_attention_forward"] = (
                _eager_attention_forward_safe
            )
            patched_globals = True
        patched += 1
    return patched


class Qwen35CosmosConditioner(nn.Module):
    """Turn Qwen3.5 multimodal hidden states into Cosmos AR soft tokens.

    Qwen3.5-2B has a 2048-wide hybrid backbone while Cosmos3-Nano uses a
    different Qwen3-VL MoT layout. A learned projection is therefore required;
    direct layer-wise checkpoint transplantation is intentionally rejected.
    """

    SYSTEM_PROMPT = (
        "You are a robot policy conditioner. Encode the current visual observation, "
        "robot state, embodiment, and instruction for joint future video and action prediction."
    )

    def __init__(
        self,
        model_path: str,
        output_dim: int,
        condition_tokens: int = 256,
        token_layout: str = "append_query_v1",
        state_dim: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        backbone_dtype: torch.dtype = torch.float32,
        attn_implementation: str = "sdpa",
        freeze_backbone: bool = True,
        feature_layer: int = 12,
        fusion_mode: str = "action_query",
        action_query_tokens: int = 16,
        state_injection: str = "post",
        action_input: str = "none",
        action_dim: int | None = None,
        image_mode: str = "tshape",
        trainable_layers: int = 0,
        chunk_history_tokens: int = 48,
        chunk_history_dim: int = 40,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        from .qwen_token_layout import native_token_count

        native_tokens = native_token_count(token_layout, condition_tokens, action_query_tokens)
        if condition_tokens < 2:
            raise ValueError("condition_tokens must leave room for one state token")
        if fusion_mode not in {"direct", "action_query"}:
            raise ValueError(f"fusion_mode must be 'direct' or 'action_query', got {fusion_mode!r}")
        if not 1 <= action_query_tokens < condition_tokens - 1:
            raise ValueError(
                "action_query_tokens must leave at least one raw Qwen token; got "
                f"{action_query_tokens} for condition_tokens={condition_tokens}"
            )
        forced_torch_fallback = _force_qwen35_torch_fallback()
        causal_conv1d_disabled = forced_torch_fallback or _disable_unusable_causal_conv1d()
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        self.backbone = AutoModelForImageTextToText.from_config(
            config, dtype=backbone_dtype, attn_implementation=attn_implementation
        ).to(device)
        patched_embeddings = _patch_vision_patch_embed_matmul(self.backbone)
        patched_rotary = _patch_text_rotary_elementwise(self.backbone)
        patched_delta = _patch_gated_delta_fallback(self.backbone)
        patched_attention = _patch_full_attention_fallback(self.backbone)
        logger.info(
            "Qwen3.5 compatibility patches: patch_embed_matmul=%d "
            "rotary_elementwise=%d gated_delta_safe=%d full_attention_safe=%d "
            "causal_conv1d_disabled=%d",
            patched_embeddings,
            patched_rotary,
            patched_delta,
            patched_attention,
            causal_conv1d_disabled,
        )
        text_cfg = getattr(self.backbone.config, "text_config", self.backbone.config)
        input_dim = int(text_cfg.hidden_size)
        self.output_dim = int(output_dim)
        self.condition_tokens = int(condition_tokens)
        self.token_layout = token_layout
        self.qwen_native_tokens = native_tokens
        self.feature_layer = int(feature_layer)
        self.fusion_mode = str(fusion_mode)
        self.action_query_tokens = int(action_query_tokens)
        if (state_injection, action_input, image_mode, trainable_layers) != (
            "post",
            "none",
            "tshape",
            0,
        ):
            raise ValueError("Expected the frozen RoboDojo conditioner")
        bridge_dtype = torch.float32
        self.token_norm = nn.LayerNorm(input_dim, device=device, dtype=bridge_dtype)
        self.token_projection = nn.Linear(input_dim, output_dim, device=device, dtype=bridge_dtype)
        self.state_projection = nn.Sequential(
            nn.LayerNorm(state_dim, device=device, dtype=torch.float32),
            nn.Linear(state_dim, output_dim, device=device, dtype=torch.float32),
        )
        self.null_state = nn.Parameter(torch.zeros(1, 1, output_dim, device=device, dtype=bridge_dtype))
        if self.fusion_mode == "action_query":
            # Versioned packing retains historical replacement for old points;
            # append_query_v1 reserves independent query slots after Qwen features.
            heads = 8 if output_dim % 8 == 0 else 4 if output_dim % 4 == 0 else 1
            self.action_queries = nn.Parameter(
                torch.empty(1, self.action_query_tokens, output_dim, device=device, dtype=bridge_dtype)
            )
            nn.init.normal_(self.action_queries, std=0.02)
            self.action_query_norm = nn.LayerNorm(output_dim, device=device, dtype=bridge_dtype)
            self.action_query_context_norm = nn.LayerNorm(output_dim, device=device, dtype=bridge_dtype)
            self.action_query_attention = nn.MultiheadAttention(
                output_dim, heads, batch_first=True, device=device, dtype=bridge_dtype
            )
            self.action_query_post_norm = nn.LayerNorm(output_dim, device=device, dtype=bridge_dtype)
            self.action_query_mlp = nn.Sequential(
                nn.Linear(output_dim, output_dim * 2, device=device, dtype=bridge_dtype),
                nn.GELU(),
                nn.Linear(output_dim * 2, output_dim, device=device, dtype=bridge_dtype),
            )
        self.chunk_history_tokens = int(chunk_history_tokens)
        if self.chunk_history_tokens:
            from .chunk_history import ChunkHistoryEncoder

            with torch.random.fork_rng(devices=[]):
                self.chunk_history = ChunkHistoryEncoder(
                    self.chunk_history_tokens, output_dim, native_dim=chunk_history_dim, device=device
                )
        self._backbone_frozen = bool(freeze_backbone)
        if freeze_backbone:
            self.backbone.requires_grad_(False)
            self.backbone.eval()
        logger.info(
            "Qwen3.5 Cosmos conditioner: input_dim=%d output_dim=%d tokens=%d "
            "backbone_dtype=%s output_dtype=%s frozen=%s layer=%d fusion=%s "
            "token_layout=%s qwen_native=%d action_queries=%d state=1",
            input_dim,
            output_dim,
            condition_tokens,
            backbone_dtype,
            bridge_dtype,
            freeze_backbone,
            self.feature_layer,
            self.fusion_mode,
            self.token_layout,
            self.qwen_native_tokens,
            self.action_query_tokens,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self._backbone_frozen:
            self.backbone.eval()
        return self

    def _messages(self, prompts: list[str], images: list[Any | None]) -> list[str]:
        rendered = []
        for prompt, image in zip(prompts, images):
            content: list[dict[str, Any]] = []
            if image is not None:
                for item in image if isinstance(image, list) else [image]:
                    content.append({"type": "image", "image": item})
            content.append({"type": "text", "text": prompt})
            messages = [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ]
            rendered.append(
                self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            )
        return rendered

    @staticmethod
    def _resample_valid_tokens(
        hidden: torch.Tensor,
        attention_mask: torch.Tensor | None,
        output_tokens: int,
        *,
        preserve_short: bool = False,
    ) -> torch.Tensor:
        pooled = []
        for i in range(hidden.shape[0]):
            valid = hidden[i]
            if attention_mask is not None:
                valid = valid[attention_mask[i].bool()]
            if valid.numel() == 0:
                raise ValueError("Qwen3.5 produced no valid conditioner tokens")
            if preserve_short and valid.shape[0] <= output_tokens:
                pad = valid.new_zeros(output_tokens - valid.shape[0], valid.shape[1])
                item = torch.cat((pad, valid), dim=0)
            else:
                item = (
                    F.interpolate(
                        valid.transpose(0, 1).unsqueeze(0).float(),
                        size=output_tokens,
                        mode="linear",
                        align_corners=False,
                    )
                    .squeeze(0)
                    .transpose(0, 1)
                )
            pooled.append(item.to(hidden.dtype))
        return torch.stack(pooled)

    def _select_hidden_state(self, hidden_states: tuple[torch.Tensor, ...]) -> torch.Tensor:
        try:
            hidden = hidden_states[self.feature_layer]
        except IndexError as error:
            raise ValueError(
                f"Qwen feature_layer={self.feature_layer} is outside the "
                f"available hidden-state range [{-len(hidden_states)}, "
                f"{len(hidden_states) - 1}]"
            ) from error
        return hidden

    def _state_token(
        self,
        state: torch.Tensor | None,
        state_valid_mask: torch.Tensor | None,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        null_state = self.null_state.expand(batch_size, -1, -1).to(dtype)
        if state is None:
            return null_state
        projected = (
            self.state_projection(state.to(device=device, dtype=torch.float32)).to(dtype).unsqueeze(1)
        )
        if state_valid_mask is None:
            return projected
        valid = torch.as_tensor(state_valid_mask, device=device, dtype=torch.bool).reshape(
            batch_size, 1, 1
        )
        return torch.where(valid, projected, null_state)

    def _fuse_action_queries(self, projected: torch.Tensor, state_token: torch.Tensor) -> torch.Tensor:
        append = getattr(self, "token_layout", "legacy_replace_v1") == "append_query_v1"
        if self.fusion_mode == "direct":
            if append:
                zeros = projected.new_zeros(
                    projected.shape[0], self.action_query_tokens, projected.shape[2]
                )
                return torch.cat((projected, zeros), dim=1)
            return projected
        raw_tokens = projected if append else projected[:, : -self.action_query_tokens]
        queries = self.action_queries.expand(projected.shape[0], -1, -1)
        queries = queries + state_token.expand(-1, self.action_query_tokens, -1)
        attended, _ = self.action_query_attention(
            self.action_query_norm(queries),
            self.action_query_context_norm(projected),
            self.action_query_context_norm(projected),
            need_weights=False,
        )
        query_tokens = queries + attended
        query_tokens = query_tokens + self.action_query_mlp(self.action_query_post_norm(query_tokens))
        return torch.cat((raw_tokens, query_tokens), dim=1)

    def forward(
        self,
        *,
        prompts: list[str],
        cam_high: torch.Tensor,
        cam_left_wrist: torch.Tensor,
        cam_right_wrist: torch.Tensor,
        camera_valid_mask: torch.Tensor | None = None,
        state: torch.Tensor | None,
        state_valid_mask: torch.Tensor | None = None,
        use_visual_context: bool = True,
        history_chunks: torch.Tensor | None = None,
        history_chunk_state: torch.Tensor | None = None,
        history_chunk_mask: torch.Tensor | None = None,
        qwen_history_images: torch.Tensor | None = None,
        qwen_history_mask: torch.Tensor | None = None,
        qwen_history_ages: torch.Tensor | None = None,
        measured_history: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        device = next(self.backbone.parameters()).device
        if (history_chunks is not None) != bool(getattr(self, "chunk_history_tokens", 0)):
            raise ValueError("chunk history inputs must match the constructed chunk_history_tokens")
        if qwen_history_images is None or not use_visual_context:
            raise ValueError("Expected main camera history and both wrists")
        if qwen_history_images is not None:
            from pelican.nn.context import execute_images

            images = []
            rewritten = []
            for i, prompt in enumerate(prompts):
                ims, roles = execute_images(
                    qwen_history_images[i],
                    qwen_history_mask[i],
                    qwen_history_ages[i],
                    cam_left_wrist[i],
                    cam_right_wrist[i],
                    camera_valid_mask[i],
                )
                images.append(ims)
                rewritten.append(
                    "Image order: "
                    + "; ".join(f"{j + 1}: {r}" for j, r in enumerate(roles))
                    + "\n"
                    + prompt
                )
            prompts = rewritten
        text = self._messages(prompts, images)
        kwargs: dict[str, Any] = {"text": text, "padding": True, "return_tensors": "pt"}
        if use_visual_context:
            kwargs["images"] = images
        else:
            kwargs.update(truncation=True, max_length=1024)
        inputs = self.processor(**kwargs)
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.backbone(
                **inputs, output_hidden_states=True, return_dict=True, use_cache=False
            )
            hidden = self._select_hidden_state(outputs.hidden_states)
        pooled = self._resample_valid_tokens(
            hidden,
            inputs.get("attention_mask"),
            getattr(self, "qwen_native_tokens", self.condition_tokens - 1),
            preserve_short=getattr(self, "token_layout", "legacy_replace_v1") == "append_query_v1",
        )
        pooled = pooled.to(self.token_norm.weight.dtype)
        projected = self.token_projection(self.token_norm(pooled))
        state_token = self._state_token(
            state,
            state_valid_mask,
            batch_size=projected.shape[0],
            device=device,
            dtype=projected.dtype,
        )
        fused = self._fuse_action_queries(projected, state_token)
        tokens = torch.cat([fused, state_token], dim=1)
        if history_chunks is not None:
            history = self.chunk_history(
                history_chunks.to(device), history_chunk_state.to(device), history_chunk_mask.to(device)
            )
            if hasattr(self.chunk_history, "geometry_residual"):
                if measured_history is None:
                    raise ValueError("Measured history with validity is required")
                native = torch.cat((history_chunks.flatten(2), history_chunk_state), dim=-1)
                history = self.chunk_history.geometry_residual(
                    history, native, measured_history, history_chunk_mask.to(device)
                )
            tokens = torch.cat([tokens, history.to(tokens.dtype)], dim=1)
        return tokens
