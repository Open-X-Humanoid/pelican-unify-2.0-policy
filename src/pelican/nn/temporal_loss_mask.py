"""Exclude downstream end padding without altering RF weights or vendor code."""

import inspect
from contextlib import contextmanager
from functools import wraps

import torch


def latent_time_validity(frames, *, anchor=False):
    """Causal VAE: frame 0, then groups of four; any real frame admits a group.

    Matches RoboDojo's padding convention. A partly padded VAE group stays valid;
    this does not claim that padding has no effect inside its receptive field.
    A memory anchor latent is prepended as an always-real clean frame.
    """
    frames = torch.as_tensor(frames)
    if frames.dtype != torch.bool or frames.ndim != 2 or frames.shape[1] != 9:
        raise ValueError("Expected bool B,9 video time validity")
    if not frames[:, 0].all() or ((~frames[:, :-1]) & frames[:, 1:]).any():
        raise ValueError("Video padding must be a suffix after a real first frame")
    latent = torch.cat((frames[:, :1], frames[:, 1:].reshape(-1, 2, 4).any(-1)), -1)
    return torch.cat((latent.new_ones(len(latent), int(anchor)), latent), -1) if anchor else latent


def masked_loss_inputs(pred, target, condition, valid, *, action, normalize_by_active):
    """Remove padded timesteps from error and divisor, keeping native conditions."""
    valid = torch.as_tensor(valid, device=pred.device)
    time = condition.shape[0]
    if valid.dtype != torch.bool or valid.shape != (time,):
        raise ValueError("Loss time mask must be bool and match the prediction timeline")
    if ((~valid[:-1]) & valid[1:]).any():
        raise ValueError("Only suffix padding is supported")
    if pred.shape != target.shape or condition.numel() != time:
        raise ValueError("Invalid temporal loss input shapes")
    if valid.all():
        return pred, target
    noisy = 1 - condition.reshape(time).to(pred.device).float()
    if normalize_by_active:
        before = noisy.sum()
        after = (noisy * valid).sum()
    else:
        before = pred.new_tensor(time)
        after = valid.sum()
    scale = (before / after.clamp_min(1)).sqrt()
    if action:
        if pred.ndim != 2 or pred.shape[0] != time:
            raise ValueError("Action prediction must be T,D")
        mask = valid[:, None]
    else:
        if pred.ndim not in (4, 5) or pred.shape[-3] != time:
            raise ValueError("Video prediction must be C,T,H,W or 1,C,T,H,W")
        mask = valid[:, None, None]
    return (torch.where(mask, pred.float(), 0) * scale, torch.where(mask, target.float(), 0) * scale)


@contextmanager
def temporal_loss_masks(
    cosmos, action_valid=None, video_valid=None, *, video_normalization="native", memory_anchor=False
):
    """Install OUTSIDE state_prefix_loss so action inputs already have 32 steps."""
    if video_normalization not in ("native", "valid_future"):
        raise ValueError(f"Unknown video loss normalization: {video_normalization}")
    if action_valid is None and video_valid is None and video_normalization == "native":
        yield
        return
    if action_valid is not None:
        action_valid = torch.as_tensor(action_valid)
        if (
            action_valid.dtype != torch.bool
            or action_valid.ndim != 2
            or action_valid.shape[1] != 32
            or not action_valid[:, 0].all()
        ):
            raise ValueError("Expected bool B,32 future action validity with a real target")
    latent_valid = (
        None if video_valid is None else latent_time_validity(video_valid, anchor=memory_anchor)
    )
    original = cosmos._compute_flow_matching_loss
    signature = inspect.signature(original)
    had_override = "_compute_flow_matching_loss" in cosmos.__dict__
    previous = cosmos.__dict__.get("_compute_flow_matching_loss")

    @wraps(original)
    def compute(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        action = values.get("action_valid_mask") is not None
        # Override only vision reduction; preserve native action/other modalities.
        vision = bool(values["pred"]) and values["pred"][0].ndim in (4, 5)
        if vision and not action and video_normalization == "valid_future":
            values["normalize_by_active"] = True
        validity = action_valid if action else latent_valid
        if validity is not None:
            preds, targets, conds = [values[k] for k in ("pred", "target", "condition_mask")]
            if not len(preds) == len(targets) == len(conds) == len(validity):
                raise ValueError("Temporal mask sample count differs from packed loss inputs")
            pairs = [
                masked_loss_inputs(
                    p,
                    t,
                    c,
                    v,
                    action=action,
                    normalize_by_active=values.get("normalize_by_active", False),
                )
                for p, t, c, v in zip(preds, targets, conds, validity)
            ]
            values["pred"] = [p for p, _ in pairs]
            values["target"] = [t for _, t in pairs]
        return original(*bound.args, **bound.kwargs)

    cosmos._compute_flow_matching_loss = compute
    try:
        yield
    finally:
        if had_override:
            cosmos._compute_flow_matching_loss = previous
        else:
            del cosmos._compute_flow_matching_loss
