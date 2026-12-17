"""
Evasion manipulations (families follow the project's earlier Table IV set).

  TRAIN_FAMS   the router sees these during training
  HELDOUT_FAMS never seen in training, so the numbers measure generalisation, not memory
"""

from __future__ import annotations

import cv2
import numpy as np

from .regions import HEADER_FRAC, logo_candidates

TRAIN_FAMS = ["logo_removal", "colour_shift"]
HELDOUT_FAMS = ["rescale", "blur_noise", "header_blank"]


def _fill(img, box):
    x1, y1, x2, y2 = box
    ring = np.concatenate([img[max(0, y1 - 3):y1, x1:x2].reshape(-1, 3),
                           img[y2:y2 + 3, x1:x2].reshape(-1, 3)])
    fill = np.median(ring, axis=0) if ring.size else np.array([255, 255, 255])
    img[y1:y2, x1:x2] = fill.astype(np.uint8)


def logo_removal(rgb, boxes=None):
    out = rgb.copy()
    for b in (boxes or logo_candidates(rgb)):
        _fill(out, b)
    return out


def colour_shift(rgb, shift=18):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + shift) % 180
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)


def rescale(rgb, f=0.55):
    h, w = rgb.shape[:2]
    s = cv2.resize(rgb, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)


def blur_noise(rgb):
    out = cv2.GaussianBlur(rgb, (5, 5), 1.4).astype(np.int16)
    out += np.random.RandomState(0).randint(-12, 13, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def header_blank(rgb):
    out = rgb.copy()
    h, w = out.shape[:2]
    _fill(out, (0, 0, w, max(8, int(HEADER_FRAC * h))))
    return out


FAMILIES = {"logo_removal": logo_removal, "colour_shift": colour_shift, "rescale": rescale,
            "blur_noise": blur_noise, "header_blank": header_blank}


def apply(name: str, rgb, boxes=None):
    if name == "clean":
        return rgb
    if name == "logo_removal":
        return logo_removal(rgb, boxes)
    return FAMILIES[name](rgb)