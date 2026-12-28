"""Bridge Cosmos sequence packing to a shared video and action diffusion transformer."""

import types

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..vision import VIEW_LAYOUT as _STAGE4_LAYOUT

VARIANT = "pf8b_stage4_adaln"
VARIANTS = ("none", VARIANT)
ADALN_COND_DIM = 256

ARCHITECTURE = dict(
    hidden_size=4096,
    intermediate_size=12288,
    num_hidden_layers=36,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    rms_norm_eps=1e-6,
    rope_theta=5000000.0,
    mrope_section=(24, 20, 20),
    latent_channels=48,
    patch_size=2,
    condition_dim=4096,
    temporal_margin=15000,
    base_fps=24.0,
    temporal_compression=4,
    attention_backend="sdpa",
    gradient_checkpointing=True,
    conditioning_mode="shared_mmdit_joint_v2",
    qkvo_lora_rank=0,
    qkvo_lora_alpha=64.0,
    ffn_lora_rank=0,
    ffn_lora_alpha=32.0,
    condition_kv_rank=0,
)
# compose_tshape: main 320x240 on top, wrist content 160x120 below-left/right, 8 px black padding.

TSHAPE_VIEW_LAYOUT = {
    "canvas_wh": list(_STAGE4_LAYOUT["canvas_wh"]),
    "regions": [dict(r) for r in _STAGE4_LAYOUT["regions"]],
}


def _default_rope_parameters(config, device=None, seq_len=None):
    """transformers<5 ``_compute_default_rope_parameters``, which PF's RoPE looks up as "default"."""
    dim = int(getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads)
    exponent = torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim
    return 1.0 / (config.rope_theta**exponent), 1.0


def build_dit(device, dtype, architecture=ARCHITECTURE):
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    ROPE_INIT_FUNCTIONS.setdefault("default", _default_rope_parameters)
    from .blocks import JointMMDiT, ModelConfig, ViewAdapter

    with torch.device("meta"):
        dit = JointMMDiT(ModelConfig(**architecture))
    dit.to(dtype)
    # Stage4 generates the shared sigma condition in FP32 outside autocast.
    # Allocate these parameters as FP32 before loading, not after BF16 rounding.
    dit.time_embedder.float()
    dit.adaln_condition.float()
    dit.to_empty(device=device)
    # Cosmos caches these frequencies in a nonpersistent buffer. to_empty discards them.
    embedder = dit.time_embedder
    embedder._timestep_frequencies = embedder._build_timestep_frequencies(
        embedder.frequency_embedding_size, max_period=10000, device=device
    )
    dit.rope.init_weights(buffer_device=device)
    dit.rope._keep_native_forward = True
    dit.view_adapter = ViewAdapter(dit.config.hidden_size)
    dit.view_adapter.to(device=device, dtype=dtype)
    return dit


class _State:
    """Per-forward routing, set by the network forward and read by the decoder."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.noisy = self.sigma = self.sample = self.cond = None


def noisy_tokens(net, packed_seq, device):
    """Noisy-token mask, owning sample and per-sample current sigma over the packed sequence."""
    n = int(packed_seq.sequence_length)
    token_sigma = torch.zeros(n, device=device, dtype=torch.float32)
    noisy = torch.zeros(n, device=device, dtype=torch.bool)
    for name in ("vision", "lidar", "action", "sound"):
        data = getattr(packed_seq, name, None)
        indexes = getattr(data, "mse_loss_indexes", None)
        if not isinstance(indexes, torch.Tensor) or not indexes.numel():
            continue
        indexes = indexes.to(device)
        timesteps = data.timesteps.to(device=device, dtype=torch.float32) * net.timestep_scale
        if timesteps.shape != indexes.shape:
            raise ValueError(f"PF8B needs one timestep per noisy {name} token")
        token_sigma[indexes] = timesteps
        noisy[indexes] = True
    lens = torch.as_tensor(list(packed_seq.sample_lens), device=device)
    sample = torch.repeat_interleave(torch.arange(len(lens), device=device), lens)
    sample = F.pad(sample, (0, n - len(sample)), value=-1)
    if bool(noisy[sample < 0].any()):
        raise ValueError("Noisy tokens must belong to a packed sample")
    sigma = token_sigma.new_zeros(len(lens))
    high = sigma.scatter_reduce(0, sample[noisy], token_sigma[noisy], reduce="amax", include_self=False)
    low = sigma.scatter_reduce(0, sample[noisy], token_sigma[noisy], reduce="amin", include_self=False)
    if not torch.equal(high, low):
        raise ValueError("PF8B DiT needs one sigma per sample")
    if not bool(((high >= 0) & (high <= 1)).all()):
        raise ValueError("Invalid per-sample sigma")
    return noisy, high, sample


def install(net, view_layout=TSHAPE_VIEW_LAYOUT):
    config = net.config
    if getattr(config, "enable_vision_modality_embeddings", False) or getattr(
        config, "enable_media_modality_embedding", False
    ):
        raise ValueError("PF8B DiT has no additive vision modality embedding")
    reference = net.vae2llm.weight
    removed = [
        net.language_model.model.layers,
        net.language_model.model.norm_moe_gen,
        net.time_embedder,
        net.vae2llm,
        net.llm2vae,
    ]
    removed_linear = sum(isinstance(m, nn.Linear) for module in removed for m in module.modules())
    net.language_model.model.layers = nn.ModuleList()
    del net.language_model.model.norm_moe_gen, net.time_embedder, net.vae2llm, net.llm2vae
    del removed
    net.dit = build_dit(reference.device, reference.dtype)
    net.dit.requires_grad_(reference.requires_grad)
    if net.dit.config.hidden_size != int(net.hidden_size):
        raise ValueError("PF8B DiT width differs from the Cosmos packed sequence")
    net.pf8b_linear_delta = sum(isinstance(m, nn.Linear) for m in net.dit.modules()) - removed_linear
    net.pf8b_weights_loaded = False
    net.pf8b_view_layout = view_layout
    state = net.pf8b_state = _State()
    base_forward = net.forward

    def forward(self, packed_seq, *args, **kwargs):
        if (args[0] if args else kwargs.get("memory")) is not None:
            raise ValueError("PF8B DiT does not support KV memory")
        if not self.pf8b_weights_loaded:
            raise RuntimeError("PF8B DiT weights are unset; call load_weights or load a PF8B checkpoint")
        state.noisy, state.sigma, state.sample = noisy_tokens(
            self, packed_seq, self.dit.vae2llm.weight.device
        )
        try:
            return base_forward(packed_seq, *args, **kwargs)
        finally:
            state.clear()

    def no_additive_time(self, timesteps, packed_seq):
        return timesteps.new_zeros(timesteps.shape[0], self.hidden_size, dtype=torch.float32)

    def encode_vision(self, packed_seq, packed_sequence, target_dtype):
        vision = packed_seq.vision
        dit = self.dit

        def vae2llm(patches):
            video, pieces, start = dit.vae2llm(patches), [], 0
            layouts = getattr(self, "pf8b_view_layouts", None)
            if layouts is not None and len(layouts) != len(vision.token_shapes):
                raise ValueError("Per-sample view layouts differ from packed vision items")
            for vi, (t, hp, wp) in enumerate(vision.token_shapes):
                n = t * hp * wp
                shape = (t, hp * dit.config.patch_size, wp * dit.config.patch_size, hp, wp)
                adapted = dit.view_adapter(
                    video[None, start : start + n],
                    shape,
                    layouts[vi] if layouts is not None else self.pf8b_view_layout,
                )[0]
                if getattr(self, "storyboard_prefix", False):
                    # Prefix index 1 is four MAIN-camera frames, never wrist views.
                    per_frame = hp * wp
                    adapted = torch.cat(
                        (
                            adapted[:per_frame],
                            video[start + per_frame : start + 2 * per_frame],
                            adapted[2 * per_frame :],
                        ),
                        dim=0,
                    )
                pieces.append(adapted)
                start += n
            if start != video.shape[0]:
                raise ValueError("Vision token shapes do not cover the packed vision tokens")
            return torch.cat(pieces)

        return self._encode_grid_stream(
            packed_seq,
            vision,
            packed_sequence,
            vae2llm=vae2llm,
            latent_channel=self.latent_channel,
            modality_embed=None,
            target_dtype=target_dtype,
        )

    def decode_vision(self, packed_seq, last_hidden_state, output_dict, original_latent_shapes=None):
        vision = packed_seq.vision
        dit = self.dit
        indexes = getattr(vision, "mse_loss_indexes", None)
        noisy = isinstance(indexes, torch.Tensor) and indexes.numel() > 0

        def llm2vae(hidden):
            cond = state.cond[1][state.sample[indexes.to(hidden.device)]] if noisy else state.cond[1, :1]
            return dit.llm2vae(dit.final_adaln(hidden, cond))

        output_dict.update(
            preds_vision=self._decode_grid_stream(
                vision,
                last_hidden_state,
                vae2llm=dit.vae2llm,
                llm2vae=llm2vae,
                latent_channel=self.latent_channel,
                patch_latent_dim=self.patch_latent_dim,
                original_latent_shapes=original_latent_shapes,
            )
        )

    def run_dit(
        self, input_pack, attention_mask=None, position_ids=None, natten_metadata_list=None, memory=None
    ):
        from cosmos_framework.data.generator.sequence_packing.runtime import (
            from_und_gen_splits,
            get_gen_seq,
            get_und_seq,
        )

        dit = net.dit
        if (
            memory is not None
            or natten_metadata_list is not None
            or input_pack.get("is_sharded", False)
            or getattr(attention_mask, "is_three_way", False)
            or getattr(attention_mask, "control_stream_token_ranges", None) is not None
            or getattr(attention_mask, "flex_block_mask", None) is not None
        ):
            raise ValueError("PF8B DiT requires unsharded full-attention two-way packs")
        sample_lens, split_lens = list(attention_mask.sample_lens), list(attention_mask.split_lens)
        if not sample_lens or list(attention_mask.attn_modes) != ["causal", "full"] * len(sample_lens):
            raise ValueError("PF8B DiT requires one UND/GEN pair per sample")
        und_lens, gen_lens = split_lens[::2], split_lens[1::2]
        if any(u < 0 or g <= 0 or u + g != n for u, g, n in zip(und_lens, gen_lens, sample_lens)):
            raise ValueError("Attention splits must match each sample boundary")
        und_padded, gen_padded = get_und_seq(input_pack), get_gen_seq(input_pack)
        nu, ng = int(input_pack["_num_causal_tokens"]), int(input_pack["_num_full_tokens"])
        if [sum(und_lens), sum(gen_lens)] != [nu, ng]:
            raise ValueError("Attention metadata and packed lengths disagree")
        stream = torch.cat([und_padded[:nu], gen_padded[:ng]])
        packed_index = torch.cat(
            [input_pack["_causal_indices"][:nu], input_pack["_full_indices"][:ng]]
        ).long()
        noisy = state.noisy[packed_index]

        order, layout, start, u0, g0 = [], [], 0, 0, nu
        for u, g in zip(und_lens, gen_lens):
            gen = torch.arange(g0, g0 + g, device=stream.device)
            clean = gen[~noisy[g0 : g0 + g]]
            order += [torch.arange(u0, u0 + u, device=stream.device), clean, gen[noisy[g0 : g0 + g]]]
            layout.append((start, u + g, u, len(clean)))
            start, u0, g0 = start + u + g, u0 + u, g0 + g
        order = torch.cat(order)
        x = stream[order].unsqueeze(0)
        positions = position_ids[:, packed_index[order]].unsqueeze(1)
        sigma, b = state.sigma, len(layout)
        with torch.autocast(device_type=x.device.type, enabled=False):
            cond = dit.adaln_condition(dit.time_embedder(torch.cat([sigma * 0, sigma])).float()).reshape(
                2, b, -1
            )
            cos, sin = dit.rope(x, positions)
        cond = cond.to(x.dtype)
        layout = tuple(layout)
        cu = torch.tensor([r[0] for r in layout] + [start], device=x.device, dtype=torch.int32)
        maxlen = max(r[1] for r in layout)
        for block in dit.blocks:
            if dit.training and dit.config.gradient_checkpointing and torch.is_grad_enabled():
                x = checkpoint(block, x, cos, sin, cond, layout, cu, maxlen, use_reentrant=False)
            else:
                x = block(x, cos, sin, cond, layout, cu, maxlen)
        state.cond = cond
        y = x[0].new_empty(x.shape[1:]).index_copy(0, order, x[0])
        out_und, out_gen = y[:nu], dit.norm(y[nu:])
        return (
            from_und_gen_splits(
                F.pad(out_und, (0, 0, 0, len(und_padded) - nu)),
                F.pad(out_gen, (0, 0, 0, len(gen_padded) - ng)),
                input_pack,
            ),
            {},
        )

    net.forward = types.MethodType(forward, net)
    net._embed_packed_timesteps = types.MethodType(no_additive_time, net)
    net._encode_vision = types.MethodType(encode_vision, net)
    net._decode_vision = types.MethodType(decode_vision, net)
    net.language_model.forward = types.MethodType(run_dit, net.language_model)
    return dict(
        variant=VARIANT,
        blocks=len(net.dit.blocks),
        adaln_cond_dim=ADALN_COND_DIM,
        attention_backend=net.dit.config.attention_backend,
        dit_parameters=sum(p.numel() for p in net.dit.parameters()),
    )
