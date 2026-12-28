import math
from dataclasses import dataclass

import torch
from cosmos_framework.model.generator.mot.modeling_utils import TimestepEmbedder
from cosmos_framework.model.generator.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from cosmos_framework.model.generator.reasoner.qwen3_vl.qwen3_vl import (
    Qwen3VLTextMLP,
    Qwen3VLTextRMSNorm,
    Qwen3VLTextRotaryEmbedding,
    rotate_half,
)
from torch import nn
from torch.nn import functional as F

MODALITY_VIDEO, MODALITY_TEXT, MODALITY_NUM = 0, 1, 2
ADALN_COMPONENTS = 6
ADALN_IDENTITY_BIAS = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0)


@dataclass
class ModelConfig:
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    condition_dim: int = 4096
    latent_channels: int = 48
    patch_size: int = 2
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5000000.0
    mrope_section: tuple = (24, 20, 20)
    temporal_margin: int = 15000
    base_fps: float = 24.0
    temporal_compression: int = 4
    gradient_checkpointing: bool = True
    attention_backend: str = "sdpa"
    conditioning_mode: str = "shared_mmdit_joint_v2"
    condition_kv_rank: int = 0
    qkvo_lora_rank: int = 0
    qkvo_lora_alpha: float = 64.0
    ffn_lora_rank: int = 0
    ffn_lora_alpha: float = 32.0

    def qwen(self):
        return Qwen3VLTextConfig(
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            rms_norm_eps=self.rms_norm_eps,
            attention_bias=False,
            rope_theta=self.rope_theta,
            hidden_act="silu",
            rope_scaling={
                "rope_type": "default",
                "mrope_interleaved": True,
                "mrope_section": list(self.mrope_section),
            },
        )


class AdaLNCondition(nn.Module):
    """Shared sigma -> conditioning vector read by every block's own projection.

    Only the bottleneck is shared. Each block owns the projection that turns
    this vector into modulation, so blocks and modalities keep independent
    timestep responses. The bottleneck can stay narrow because the input is a
    single scalar: every modulation curve is a combination of ``cond_dim``
    learned basis functions of sigma.
    """

    def __init__(self, hidden_size, cond_dim):
        super().__init__()
        self.proj_in = nn.Linear(hidden_size, cond_dim, bias=True)

    def reset_parameters(self):
        std = 1.0 / math.sqrt(self.proj_in.in_features)
        nn.init.trunc_normal_(self.proj_in.weight, std=std, a=-3 * std, b=3 * std)
        nn.init.zeros_(self.proj_in.bias)

    def forward(self, time_embedding):
        return F.silu(self.proj_in(time_embedding))


class BlockAdaLN(nn.Module):
    """Per-block projection producing [MODALITY_NUM, 6, hidden] modulation."""

    def __init__(self, hidden_size, cond_dim):
        super().__init__()
        self.hidden_size = hidden_size
        self.proj = nn.Linear(cond_dim, MODALITY_NUM * ADALN_COMPONENTS * hidden_size, bias=True)

    def reset_parameters(self):
        # Zero weight plus identity bias preserves the original block function
        # mathematically before the first optimizer step. Numerical identity
        # must also be checked in the execution dtype. Do not use gate=0 here:
        # it would collapse every block to the identity and void the PF weights.
        nn.init.zeros_(self.proj.weight)
        with torch.no_grad():
            bias = self.proj.bias.view(MODALITY_NUM, ADALN_COMPONENTS, self.hidden_size)
            for index, value in enumerate(ADALN_IDENTITY_BIAS):
                bias[:, index].fill_(value)

    def forward(self, cond):
        return self.proj(cond).view(MODALITY_NUM, ADALN_COMPONENTS, self.hidden_size)


class FinalAdaLN(nn.Module):
    """Trainable time-conditioned affine after output RMSNorm (scale, shift)."""

    def __init__(self, hidden_size, cond_dim):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * hidden_size, bias=True)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, normalized_video, cond):
        # Master parameters may remain FP32 while activations are BF16. Let
        # autocast choose linear compute precision, then preserve the norm's
        # output dtype for the affine rather than promoting it accidentally.
        mod = self.proj(cond.to(self.proj.weight.dtype)).to(normalized_video.dtype)
        scale, shift = mod.chunk(2, dim=-1)
        return normalized_video * (1 + scale) + shift


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        for name, heads in [
            ("q", c.num_attention_heads),
            ("k", c.num_key_value_heads),
            ("v", c.num_key_value_heads),
        ]:
            setattr(self, name + "_proj", nn.Linear(c.hidden_size, heads * c.head_dim, bias=False))
        self.o_proj = nn.Linear(c.num_attention_heads * c.head_dim, c.hidden_size, bias=False)
        self.q_norm = Qwen3VLTextRMSNorm(c.head_dim, eps=c.rms_norm_eps)
        self.k_norm = Qwen3VLTextRMSNorm(c.head_dim, eps=c.rms_norm_eps)


class RoutedBlock(nn.Module):
    def __init__(self, c, cond_dim):
        super().__init__()
        self.norm1 = Qwen3VLTextRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.norm2 = Qwen3VLTextRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.attn = Attention(c)
        self.ffn = Qwen3VLTextMLP(c.qwen())
        self.adaln = BlockAdaLN(c.hidden_size, cond_dim)
        self.adaln.reset_parameters()


class JointMMDiT(nn.Module):
    def __init__(self, c=None, adaln_cond_dim=256):
        super().__init__()
        c = c or ModelConfig()
        if c.condition_dim != c.hidden_size:
            raise ValueError("condition_dim must equal hidden_size")
        if c.num_hidden_layers < 1 or adaln_cond_dim < 1:
            raise ValueError("Need positive depth and AdaLN condition width")
        if c.qkvo_lora_rank or c.ffn_lora_rank or c.condition_kv_rank:
            raise ValueError("This architecture has no LoRA or independent condition-KV adapters")
        self.config = c
        self.adaln_cond_dim = int(adaln_cond_dim)

        self.vae2llm = nn.Linear(c.patch_size**2 * c.latent_channels, c.hidden_size)
        self.llm2vae = nn.Linear(c.hidden_size, c.patch_size**2 * c.latent_channels)
        self.time_embedder = TimestepEmbedder(c.hidden_size)
        self.adaln_condition = AdaLNCondition(c.hidden_size, self.adaln_cond_dim)
        self.adaln_condition.reset_parameters()
        self.blocks = nn.ModuleList(
            [PackedBlock(c, self.adaln_cond_dim) for _ in range(c.num_hidden_layers)]
        )
        self.norm = Qwen3VLTextRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.final_adaln = FinalAdaLN(c.hidden_size, self.adaln_cond_dim)
        self.rope = Qwen3VLTextRotaryEmbedding(c.qwen())
        # Architecture only: caller owns optimizer/freezing policy.


def route(x, table, layout, shift=None):
    pieces = []
    for i, (start, length, nt, nfirst) in enumerate(layout):
        for lo, hi, t, m in (
            (start, start + nt, 1, MODALITY_TEXT),
            (start + nt, start + nt + nfirst, 0, MODALITY_VIDEO),
            (start + nt + nfirst, start + length, 1, MODALITY_VIDEO),
        ):
            value = x[:, lo:hi] * ((1 + table[t, i, m]) if shift is not None else table[t, i, m])
            if shift is not None:
                value = value + shift[t, i, m]
            pieces.append(value)
    return torch.cat(pieces, dim=1)


class PackedBlock(RoutedBlock):
    def forward(self, x, cos, sin, cond, layout, cu, maxlen=None):
        batch = len(layout)
        mod = (
            self.adaln.proj(cond).view(2, batch, MODALITY_NUM, ADALN_COMPONENTS, x.shape[-1]).to(x.dtype)
        )
        sm, cm, gm, sf, cf, gf = mod.unbind(dim=3)
        h = route(self.norm1(x), cm, layout, sm)
        a = self.attn
        c = a.c
        total = h.shape[1]
        q = a.q_norm(a.q_proj(h).view(1, total, c.num_attention_heads, c.head_dim))
        k = a.k_norm(a.k_proj(h).view(1, total, c.num_key_value_heads, c.head_dim))
        v = a.v_proj(h).view(1, total, c.num_key_value_heads, c.head_dim)
        q, k = q.to(v.dtype).transpose(1, 2), k.to(v.dtype).transpose(1, 2)
        co, si = cos.unsqueeze(1), sin.unsqueeze(1)
        q, k = q * co + rotate_half(q) * si, k * co + rotate_half(k) * si
        if c.attention_backend == "flash2":
            from flash_attn import flash_attn_varlen_func

            y = flash_attn_varlen_func(
                q.transpose(1, 2)[0],
                k.transpose(1, 2)[0],
                v[0],
                cu,
                cu,
                maxlen,
                maxlen,
                dropout_p=0.0,
                causal=False,
            ).reshape(1, total, -1)
        else:
            parts = []
            vv = v.transpose(1, 2)
            for start, length, _, _ in layout:
                end = start + length
                y = F.scaled_dot_product_attention(
                    q[:, :, start:end],
                    k[:, :, start:end],
                    vv[:, :, start:end],
                    is_causal=False,
                    dropout_p=0.0,
                    enable_gqa=True,
                ).transpose(1, 2)
                parts.append(y.reshape(1, length, -1))
            y = torch.cat(parts, dim=1)
        u = x + route(a.o_proj(y), gm, layout)
        h = route(self.norm2(u), cf, layout, sf)
        return u + route(self.ffn(h), gf, layout)


ROLES = ("left_wrist", "right_wrist", "wrist_unspecified")


def region_weights(layout, t, hp, wp, *, device, spatial_stride=32):
    weights = torch.zeros(hp, wp, 3, device=device, dtype=torch.float32)
    if layout is None:
        return weights.reshape(1, hp * wp, 3).expand(t, -1, -1).reshape(t * hp * wp, 3)
    width, height = layout["canvas_wh"]
    if (
        (width + spatial_stride - 1) // spatial_stride,
        (height + spatial_stride - 1) // spatial_stride,
    ) != (wp, hp):
        raise ValueError("RGB canvas/view regions do not bind the actual latent patch grid")
    x0 = torch.arange(wp, device=device, dtype=torch.float32) * spatial_stride
    y0 = torch.arange(hp, device=device, dtype=torch.float32) * spatial_stride
    seen = set()
    for region in layout["regions"]:
        role = region["role"]
        if role not in ROLES or role in seen:
            raise ValueError("Duplicate or unknown camera identity")
        seen.add(role)
        x, y, w, h = region["xywh"]
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
            raise ValueError("View content is outside RGB canvas")
        xs = (
            torch.minimum(x0 + spatial_stride, x0.new_tensor(x + w))
            - torch.maximum(x0, x0.new_tensor(x))
        ).clamp_min(0)
        ys = (
            torch.minimum(y0 + spatial_stride, y0.new_tensor(y + h))
            - torch.maximum(y0, y0.new_tensor(y))
        ).clamp_min(0)
        weights[:, :, ROLES.index(role)] = ys[:, None] * xs[None, :] / (spatial_stride**2)
    if (weights.sum(-1) > 1.000001).any():
        raise ValueError("Overlapping camera content regions")
    return weights.reshape(1, hp * wp, 3).expand(t, -1, -1).reshape(t * hp * wp, 3)


class ViewAdapter(nn.Module):
    def __init__(self, hidden_size, patch_size=2):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(3, hidden_size))
        self.spatial_stride = 16 * patch_size  # frozen Wan VAE spatial compression

    def forward(self, video, shape, layout):
        t, h, w, hp, wp = shape
        weights = region_weights(
            layout, t, hp, wp, device=video.device, spatial_stride=self.spatial_stride
        )
        # Compute zero gradients for all rows on main-only samples, so packed
        # ranks with different view availability still use the same parameter set.
        delta = weights.to(self.offset.dtype) @ self.offset
        return video + delta.to(video.dtype).unsqueeze(0)
