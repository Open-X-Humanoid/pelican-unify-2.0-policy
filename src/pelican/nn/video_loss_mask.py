"""Exclude absent camera tiles while retaining Cosmos's RF loss weighting."""

from contextlib import contextmanager
from copy import copy

import torch
import torch.nn.functional as F


def latent_spatial_mask(canvas_mask, prediction):
    """Keep only latent cells fully covered by valid pixels; no VAE RF claim."""
    mask = torch.as_tensor(canvas_mask, device=prediction.device)
    # The vendor grid decoder returns one [1,C,T,H,W] item; some probe
    # paths squeeze the singleton. Never accept a real batched item here:
    # each packed item must retain its own camera mask.
    valid_layout = prediction.ndim == 4 or (prediction.ndim == 5 and prediction.shape[0] == 1)
    if mask.ndim != 2 or mask.dtype != torch.bool or not valid_layout:
        raise ValueError(
            "video loss mask requires bool H,W canvas and C,T,H,W or 1,C,T,H,W prediction; "
            f"got mask={tuple(mask.shape)}/{mask.dtype}, prediction={tuple(prediction.shape)}"
        )
    return F.adaptive_avg_pool2d(mask[None, None].float(), prediction.shape[-2:])[0, 0] >= (1.0 - 1e-6)


@contextmanager
def masked_cosmos_video_loss(cosmos, canvas_masks):
    """Scope the local adapter to one forward; do not change the vendor submodule.

    Cosmos already owns RF time weights, temporal masks, active normalization,
    DP sample scaling and modality weights. Scaling valid prediction/target
    pairs by sqrt(total_area / valid_area) before its squared error preserves
    all of those rules while excluding invalid cells from the spatial divisor.
    Only loss inputs change: denoising outputs/targets used by probes stay intact.
    """
    original = cosmos._compute_losses
    had_override = "_compute_losses" in cosmos.__dict__
    previous = cosmos.__dict__.get("_compute_losses")
    observation = {}

    def compute_losses(*args, **kwargs):
        if args:
            raise TypeError("Expected Cosmos keyword-only loss call; review upstream API")
        predictions = kwargs["out_net"]["preds_vision"]
        noised = kwargs["gen_data_noised"]
        targets = noised.vt_target_vision
        if len(canvas_masks) != len(predictions) or len(targets) != len(predictions):
            raise ValueError("video loss mask must match the packed vision item order/count")
        masked_predictions, masked_targets, masks = [], [], []
        for canvas, pred, target in zip(canvas_masks, predictions, targets):
            if pred.shape != target.shape:
                raise ValueError("video prediction/target shapes must match")
            mask = latent_spatial_mask(canvas, pred)
            scale = (mask.numel() / mask.sum().float().clamp_min(1)).sqrt()
            masked_predictions.append(torch.where(mask, pred.float(), 0.0) * scale)
            masked_targets.append(torch.where(mask, target.float(), 0.0) * scale)
            masks.append(mask)
        masked_noised = copy(noised)
        masked_noised.vt_target_vision = masked_targets
        result = original(
            **{
                **kwargs,
                "out_net": {**kwargs["out_net"], "preds_vision": masked_predictions},
                "gen_data_noised": masked_noised,
            }
        )
        observation["video_loss_spatial_mask"] = masks
        return result

    cosmos._compute_losses = compute_losses
    try:
        yield observation
        if "video_loss_spatial_mask" not in observation:
            raise RuntimeError("Cosmos did not consume the video loss mask")
    finally:
        if had_override:
            cosmos._compute_losses = previous
        else:
            del cosmos._compute_losses
