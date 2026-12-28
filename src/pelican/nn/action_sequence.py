"""Versioned action time layout; the state prefix uses the existing 64D encoder.

Dataset targets remain 32 future commands. The optional 33rd input slot is an
absolute current state, not a future label or a command to execute. State
validity is used upstream to sanitize values, never concatenated to this input.
"""

import inspect
from contextlib import contextmanager
from dataclasses import replace

import torch

FUTURE_ACTIONS = "future32"
STATE_PREFIX = "state_prefix33"
ACTION_SEQUENCE_LAYOUTS = (FUTURE_ACTIONS, STATE_PREFIX)


def prefix_sequence_plan(plan):
    """Explicit t0 state in WAM AND policy; do not rely on length heuristics."""
    return replace(plan, condition_frame_indexes_action=[0], action_start_frame_offset=0)


def prepend_state(actions, future_valid, state):
    if actions.ndim != 3 or actions.shape[1:] != (32, 64):
        raise ValueError("state_prefix33 requires B,32,64 future actions")
    if state.shape != (actions.shape[0], 64) or not torch.isfinite(state).all():
        raise ValueError("state prefix must be finite B,64 absolute state")
    if future_valid.shape != (actions.shape[0], 64) or future_valid.dtype != torch.bool:
        raise ValueError("Future action validity must be bool B,64")
    values = torch.cat((state.to(actions)[:, None], actions), dim=1)
    # This is an operational loss/noise mask, NOT 64 extra model features.
    # All sanitized state values survive, including EE whose future is invalid.
    valid = torch.cat(
        (torch.ones_like(future_valid)[:, None], future_valid[:, None].expand(-1, 32, -1)), dim=1
    )
    return values, valid


def future_actions(action, layout):
    if layout == FUTURE_ACTIONS:
        return action
    if layout != STATE_PREFIX or action.ndim != 2 or action.shape != (33, 64):
        raise ValueError("Expected 33x64 sampled action with a current-state prefix")
    return action[1:]


@contextmanager
def state_prefix_loss(cosmos, layout):
    """Keep Cosmos RF weighting, but evaluate precisely the 32 future targets.

    The pinned vendor noise/sampler paths broadcast [T,D] validity by elementwise
    multiplication; they preserve the clean prefix with their condition masks.
    Its loss assumes a 1D channel mask, so adapt ONLY the action loss here. Keeping
    32 steps in this call also preserves the old denominator and per-time weights.
    No vendor files or global functions are patched.
    """
    if layout == FUTURE_ACTIONS:
        yield
        return
    if layout != STATE_PREFIX:
        raise ValueError(layout)
    original = cosmos._compute_flow_matching_loss
    signature = inspect.signature(original)
    had_override = "_compute_flow_matching_loss" in cosmos.__dict__
    previous = cosmos.__dict__.get("_compute_flow_matching_loss")

    def compute(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        masks = values.get("action_valid_mask")
        if masks is not None:
            preds, targets, conditions = (values[k] for k in ("pred", "target", "condition_mask"))
            if not (len(masks) == len(preds) == len(targets) == len(conditions)):
                raise ValueError("Prefix action loss item counts differ")
            for pred, target, cond, mask in zip(preds, targets, conditions, masks):
                if (
                    pred.shape != (33, 64)
                    or target.shape != pred.shape
                    or cond.shape != (33, 1)
                    or cond[0].item() != 1
                    or cond[1:].any()
                    or mask is None
                    or mask.shape != pred.shape
                    or mask.dtype != torch.bool
                    or not mask[0].all()
                    or not torch.equal(mask[1:], mask[1:2].expand(32, -1))
                ):
                    raise ValueError("Invalid state_prefix33 action loss contract")
            values["pred"] = [x[1:] for x in preds]
            values["target"] = [x[1:] for x in targets]
            values["condition_mask"] = [x[1:] for x in conditions]
            values["action_valid_mask"] = [x[1] for x in masks]
            times = values["timesteps"]
            if times.ndim == 2 and times.shape[1] > 1:
                if times.shape[1] != 33:
                    raise ValueError("Per-step action timesteps must include the state prefix")
                values["timesteps"] = times[:, 1:]
        return original(*bound.args, **bound.kwargs)

    cosmos._compute_flow_matching_loss = compute
    try:
        yield
    finally:
        if had_override:
            cosmos._compute_flow_matching_loss = previous
        else:
            del cosmos._compute_flow_matching_loss
