"""Sample a shared flow time and apply a normalized weight to action loss."""

import inspect
import math
from contextlib import ExitStack, contextmanager
from functools import lru_cache, wraps

import torch


def bell(sigma):
    # Match OpenWAM's arithmetic in model timestep units (1000*sigma).
    return (torch.exp(-2 * ((sigma * 1000 - 500) / 1000).square()) - math.exp(-0.5)).clamp_min(0)


@lru_cache(None)
def openwam_grid():
    u = torch.linspace(1.0, 0.0, 1001, dtype=torch.float32)[:-1]
    return 5 * u / (1 + 4 * u)


@contextmanager
def _override(owner, key, value):
    present, previous = key in owner.__dict__, owner.__dict__.get(key)
    setattr(owner, key, value)
    try:
        yield
    finally:
        if present:
            setattr(owner, key, previous)
        else:
            delattr(owner, key)


@contextmanager
def action_weighted_flow(cosmos):
    metrics = {}
    cfg = cosmos.config.rectified_flow_training_config
    if cfg.independent_action_schedule or cfg.use_discrete_rf:
        raise ValueError("Expected shared continuous video and action time")
    video, action = cosmos.rectified_flow_video, cosmos.rectified_flow_action
    original_sample = video.sample_train_time
    original_noise = cosmos._add_noise_to_input
    original_loss = cosmos._compute_flow_matching_loss
    noise_signature, loss_signature = inspect.signature(original_noise), inspect.signature(original_loss)
    state = {}

    @wraps(original_sample)
    def sample(batch_size, iteration=None, shifts=None):
        if "sigma" in state or shifts is None or tuple(shifts.shape) != (batch_size,):
            raise ValueError("Expected exactly one resolved video shift per sample")
        generator = None
        if iteration is not None and torch.are_deterministic_algorithms_enabled():
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            generator = torch.Generator().manual_seed(iteration * 65536 + rank)
        indices = torch.randint(1000, (batch_size,), generator=generator, device="cpu")
        sigma = openwam_grid()[indices].to(device=video.device, dtype=video.dtype)
        z = sigma.new_full((batch_size,), float(bell(openwam_grid()).mean()))
        state.update(sigma=sigma, normalizer=z)
        return sigma

    @wraps(original_noise)
    def add_noise(*args, **kwargs):
        bound = noise_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        v = bound.arguments
        sigma = state.get("sigma")
        clean = v["gen_data_clean"]
        if (
            sigma is None
            or clean.is_image_batch
            or v["sigmas_action"] is not None
            or clean.x0_tokens_action is None
            or len(clean.x0_tokens_action) != sigma.numel()
            or len(clean.x0_tokens_vision) != sigma.numel()
            or not torch.equal(v["sigmas"], sigma[:, None])
        ):
            raise ValueError("Expected one video and one action stream per sample with shared sigma")
        state["noise_checked"] = True
        # Original method uses independent Gaussian draws and clean condition masks.
        result = original_noise(*bound.args, **bound.kwargs)
        errors = []
        packed = v["packed_sequence"]
        for i, (sv, sa) in enumerate(zip(result.sigmas_vision, result.sigmas_action)):
            expected_v = sigma[i].to(sv) * (1 - packed.vision.condition_mask[i])
            expected_a = sigma[i].to(sa) * (1 - packed.action.condition_mask[i])
            errors.extend(((sv - expected_v).abs().max(), (sa - expected_a).abs().max()))
        error = torch.stack(errors).max()
        if error > 1e-6:
            raise ValueError("Actual video/action noising sigmas differ from the shared schedule")
        metrics["aux/time_sigma_branch_max_error"] = error.detach()
        return result

    @wraps(original_loss)
    def compute(*args, **kwargs):
        bound = loss_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        v = bound.arguments
        native_loss, raw = original_loss(*bound.args, **bound.kwargs)
        if v["rectified_flow"] is not action:
            return native_loss, raw
        sigma = state.get("sigma")
        if (
            sigma is None
            or not state.get("noise_checked")
            or not v["has_valid_tokens"]
            or raw.shape != sigma.shape
            or v.get("action_valid_mask") is None
            or not torch.equal(v["timesteps"], sigma[:, None].to(v["timesteps"]) * 1000)
        ):
            raise ValueError("Action loss must use the same per-sample sigma as native noising")
        weights = bell(sigma.float()) / state["normalizer"].float()
        # The native batch mean includes zero-loss video-only rows. Preserve
        # that denominator; validity comes from joint/EE masks, not has_action.
        weighted = (raw * weights.to(raw)).mean()
        metrics.update(
            {
                "aux/action_loss_unweighted": raw.detach().mean(),
                "aux/action_loss_weighted": weighted.detach(),
                "aux/action_time_weight_mean": weights.detach().mean(),
                "aux/noise_sigma_mean": sigma.detach().mean(),
            }
        )
        for name, selected in (
            ("low", sigma < 0.25),
            ("mid", (sigma >= 0.25) & (sigma < 0.75)),
            ("high", sigma >= 0.75),
        ):
            metrics[f"aux/noise_fraction_{name}"] = selected.float().mean()
            # Sums/counts permit unbiased aggregation over multiple log entries.
            metrics[f"aux/action_raw_{name}_sum"] = (raw.detach() * selected).sum()
            metrics[f"aux/action_raw_{name}_count"] = selected.float().sum()
        state["action_checked"] = True
        return weighted, raw

    with ExitStack() as stack:
        stack.enter_context(_override(video, "sample_train_time", sample))
        stack.enter_context(_override(cosmos, "_add_noise_to_input", add_noise))
        stack.enter_context(_override(cosmos, "_compute_flow_matching_loss", compute))
        yield metrics
        if not state.get("action_checked"):
            raise ValueError("Missing video or action loss")
