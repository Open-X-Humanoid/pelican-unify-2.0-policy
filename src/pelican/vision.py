"""Compose head and wrist images on a 320 by 368 RGB canvas."""

import random
from contextlib import contextmanager
from fractions import Fraction

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance

MAIN_WH = (320, 240)
SPATIAL_ALIGN = 16
RESAMPLE = Image.Resampling.LANCZOS
CONTRACT = "stage4_contain_main320x240_canvas320x368_v1"


def contain_size(sw, sh, width, height):
    scale = min(Fraction(width, sw), Fraction(height, sh))
    return max(1, int(sw * scale)), max(1, int(sh * scale))


def canvas_layout(main_wh=MAIN_WH, wrist_source_wh=((640, 480), (640, 480))):
    """Content rectangles for a left/right wrist pair."""
    w, h = main_wh
    if w % SPATIAL_ALIGN or h % SPATIAL_ALIGN:
        raise ValueError("Prepared main must retain VAE-aligned geometry")
    bottom = h // 2
    height = ((h + bottom + SPATIAL_ALIGN - 1) // SPATIAL_ALIGN) * SPATIAL_ALIGN
    regions = []
    for i, (role, (sw, sh)) in enumerate(zip(("left_wrist", "right_wrist"), wrist_source_wh)):
        fw, fh = contain_size(sw, sh, w // 2, bottom)
        regions.append(
            {"role": role, "xywh": [i * (w // 2) + (w // 2 - fw) // 2, h + (bottom - fh) // 2, fw, fh]}
        )
    return {
        "canvas_wh": [w, height],
        "main_xywh": [0, 0, w, h],
        "regions": regions,
        "bottom_alignment_padding": height - h - bottom,
    }


VIEW_LAYOUT = canvas_layout()
CANVAS_WH = tuple(VIEW_LAYOUT["canvas_wh"])
SLOT_WH = (MAIN_WH[0] // 2, MAIN_WH[1] // 2)


def prepare_view(image, role):
    """Resize one decoded camera image to its exact canvas content size; never stretch."""
    sw, sh = image.size
    if role == "main":
        target = MAIN_WH
        if sw * target[1] != sh * target[0] or sw < target[0]:
            raise ValueError(
                f"Main view {sw}x{sh} does not downsize to {target} without crop/stretch/upscale"
            )
    else:
        target = contain_size(sw, sh, *SLOT_WH)
        region = VIEW_LAYOUT["regions"][0 if role == "left_wrist" else 1]["xywh"]
        if list(target) != region[2:]:
            raise ValueError(
                f"Wrist {sw}x{sh} content {target} differs from fixed camera region {region}"
            )
    return image if image.size == target else image.resize(target, RESAMPLE)


LAYOUT_SENTENCE = (
    "The main view is above; the robot left-wrist view is below-left and the robot right-wrist view is "
    "below-right. All views depict the same episode at corresponding frame times. Scene and "
    "object-direction descriptions refer to the main view; left/right arm and wrist identities refer to "
    "the robot, not screen position. Black borders are layout padding."
)


def layout_prompt(text):
    """Describe the camera layout before the instruction, preserving empty prompts."""
    if not isinstance(text, str):
        raise ValueError("Prompt must be a string")
    if text == "":
        return ""
    return LAYOUT_SENTENCE + "\n\n" + text


CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
SLOTS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
TIMING = {"video_offsets": range(0, 33, 4)}
SIZES = ((240, 320), (120, 160), (120, 160))
ROLES = ("main", "left_wrist", "right_wrist")


def contain_box(source_hw, target_hw):
    sh, sw = source_hw
    th, tw = target_hw
    if min(sh, sw, th, tw) <= 0:
        raise ValueError("Image dimensions must be positive")
    scale = min(Fraction(tw, sw), Fraction(th, sh))
    w, h = max(1, int(sw * scale)), max(1, int(sh * scale))
    return ((tw - w) // 2, (th - h) // 2, w, h)


def prepare_frames(frames, target_hw):
    """RGB [T,3,H,W] -> contained RGB and its exact content rectangle."""
    x, y, w, h = contain_box(frames.shape[-2:], target_hw)
    th, tw = target_hw
    result = []
    for frame in frames:
        image = Image.fromarray(
            frame.mul(255).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        )
        image = image.resize((w, h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (tw, th))
        canvas.paste(image, (x, y))
        result.append(torch.from_numpy(np.array(canvas, copy=True)).permute(2, 0, 1).float() / 255)
    return torch.stack(result), torch.tensor((x, y, w, h), dtype=torch.long)


def full_boxes():
    return torch.tensor([[0, 0, w, h] for h, w in SIZES], dtype=torch.long)


@contextmanager
def view_layout_scope(model, batch):
    net = model.cosmos.net
    if not hasattr(net, "dit") or "camera_content_boxes" not in batch:
        yield
        return
    boxes = torch.as_tensor(batch["camera_content_boxes"]).cpu()
    valid = torch.as_tensor(batch["camera_valid_mask"]).bool().cpu()
    if boxes.shape != (len(valid), 3, 4) or valid.shape != (len(boxes), 3):
        raise ValueError("Per-sample Stage4 layout shape differs")
    layouts = []
    for sample_boxes, sample_valid in zip(boxes, valid):
        regions = []
        for j in (1, 2):
            if bool(sample_valid[j]):
                x, y, w, h = sample_boxes[j].tolist()
                regions.append(dict(role=ROLES[j], xywh=[x + (j - 1) * 160, y + 240, w, h]))
        layouts.append(dict(canvas_wh=[320, 368], regions=regions))
    previous = getattr(net, "pf8b_view_layouts", None)
    net.pf8b_view_layouts = layouts
    try:
        yield
    finally:
        net.pf8b_view_layouts = previous


def decode_jpeg(value):
    # The corpus encoded RGB with cv2.imencode. cv2.imdecode restores that
    # original order; PIL decoding or an extra BGR->RGB swap would invert R/B.
    if isinstance(value, np.ndarray) and (value.dtype != np.uint8 or value.ndim != 1):
        raise ValueError("Expected 1D uint8 JPEG entry")
    encoded = value.tobytes() if isinstance(value, (np.ndarray, np.bytes_)) else bytes(value)
    array = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
    if array is None:
        raise ValueError("Invalid HDF5 JPEG")
    return Image.fromarray(array)


def split_views(canvas):
    """[T,C,H,W] Stage4 canvas -> main and wrist content regions (padding excluded)."""

    views = []
    for x, y, w, h in [VIEW_LAYOUT["main_xywh"]] + [r["xywh"] for r in VIEW_LAYOUT["regions"]]:
        views.append(canvas[:, :, y : y + h, x : x + w])
    return views


def tshape_frame(handle, index, factors, *, image_cache=None, cache_namespace=None, fast_tensor=False):
    """Stage4 view sizes before clip-shared color jitter; cache only unaugmented RGB.

    Jitter acts on the camera content (main + wrist regions, which fill the slots for
    4:3 sources); the alignment padding stays black as in Stage4.
    """

    views = []
    for cam, role in zip(CAMERAS, ("main", "left_wrist", "right_wrist")):

        def decode():
            return prepare_view(decode_jpeg(handle[f"vision/{cam}/colors"][index]), role)

        image = (
            image_cache.get((cache_namespace, cam, index, CONTRACT), decode)
            if image_cache is not None
            else decode()
        )
        views.append(image)
    main = VIEW_LAYOUT["main_xywh"]
    boxes = [main] + [r["xywh"] for r in VIEW_LAYOUT["regions"]]
    content_h = max(y + h for _, y, _, h in boxes)
    content = Image.new("RGB", (CANVAS_WH[0], content_h))
    for image, (x, y, w, h) in zip(views, boxes):
        content.paste(image, (x, y))
    if factors is not None:
        for cls, factor in zip(
            (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color), factors
        ):
            content = cls(content).enhance(factor)
    canvas = Image.new("RGB", CANVAS_WH)
    canvas.paste(content, (0, 0))
    array = np.array(canvas, copy=True)
    return array if fast_tensor else torch.from_numpy(array).permute(2, 0, 1).float() / 255


def image_window(
    handle,
    start,
    length,
    *,
    augment,
    image_cache=None,
    cache_namespace=None,
    fast_tensor=False,
    anchor_index=None,
):
    """The optional episode anchor shares exactly the window's color jitter."""
    factors = [1 + random.uniform(-0.2, 0.2) for _ in range(3)] if augment else None
    options = dict(image_cache=image_cache, cache_namespace=cache_namespace, fast_tensor=fast_tensor)
    frames = [
        tshape_frame(handle, min(start + offset, length - 1), factors, **options)
        for offset in TIMING["video_offsets"]
    ]
    video = (
        torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous().float() / 255
        if fast_tensor
        else torch.stack(frames)
    )
    high, left, right = split_views(video)
    item = dict(
        video_cam_high=high,
        video_cam_left_wrist=left,
        video_cam_right_wrist=right,
        video=high,
        video_time_valid_mask=torch.tensor([start + k < length for k in TIMING["video_offsets"]]),
        camera_valid_mask=torch.ones(3, dtype=torch.bool),
    )
    if anchor_index is not None:
        if anchor_index == start:
            anchor = video[:1]
        else:
            options["fast_tensor"] = False
            anchor = tshape_frame(handle, anchor_index, factors, **options)[None]
        high, left, right = split_views(anchor)
        item.update(
            video_anchor_cam_high=high,
            video_anchor_cam_left_wrist=left,
            video_anchor_cam_right_wrist=right,
        )
    from .history import image_history

    known = {start: item["video_cam_high"][0]}
    if anchor_index == 0:
        known[0] = item["video_anchor_cam_high"][0]

    def main_at(i):
        if i not in known:
            opt = dict(options)
            opt["fast_tensor"] = False
            known[i] = split_views(tshape_frame(handle, i, factors, **opt)[None])[0][0]
        return known[i]

    item.update(image_history(start, main_at))
    return item
