"""
Step 1 — find the parts of the page.

Regions are deliberately cheap and detector-free so the system runs on any screenshot:

  page    the whole first screen (the old whole-page view, kept as a baseline channel)
  header  the top band, where brand identity lives
  logo    up to 4 compact blobs in the top band (a heuristic, NOT a trained detector)
  tile    a 3x3 grid, compared position by position

A trained detector (e.g. Phishpedia's) can be added by returning extra ("logo", i, box)
entries from `propose`; nothing downstream changes.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

GRID = (3, 3)
HEADER_FRAC = 0.18


def _parse_boxes(path, orig_w, orig_h, logo_class=0):
    """-> list of (x1, y1, x2, y2, confidence) in original pixels, most confident first."""
    return [b[:4] for b in _parse_scored(path, orig_w, orig_h, logo_class)]


def _parse_scored(path, orig_w, orig_h, logo_class=0):
    """Logo boxes from the dataset's coordinate file, in ORIGINAL pixel coordinates.

    Accepts the common layouts, one box per line (extra text such as brackets is ignored):
        x1 y1 x2 y2                 pixels
        cls x1 y1 x2 y2             pixels with a class id (only `logo_class` is kept)
        cx cy w h                   YOLO, normalised to 0..1
        cls cx cy w h [conf]        YOLO with class id (and optional confidence)
        [[x1, y1, x2, y2], ...]     several pixel boxes on one line
        (x1, y1, x2, y2)  conf      Phishpedia: pixel box then detector confidence
    """
    out = []
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", line)]
        if len(nums) < 4:
            continue
        cls, conf = None, None
        if len(nums) == 5 and "(" in line and not float(nums[0]).is_integer():
            conf, nums = nums[4], nums[:4]              # Phishpedia "(x1, y1, x2, y2)  conf"
        if len(nums) in (5, 6) and float(nums[0]).is_integer() and all(0 <= v <= 1.0001 for v in nums[1:5]):
            cls, (cx, cy, bw, bh) = int(nums[0]), nums[1:5]
            cand = [(cx - bw / 2) * orig_w, (cy - bh / 2) * orig_h, (cx + bw / 2) * orig_w, (cy + bh / 2) * orig_h]
            boxes = [cand]
        elif len(nums) == 4 and all(0 <= v <= 1.0001 for v in nums):
            cx, cy, bw, bh = nums
            boxes = [[(cx - bw / 2) * orig_w, (cy - bh / 2) * orig_h, (cx + bw / 2) * orig_w, (cy + bh / 2) * orig_h]]
        elif len(nums) == 5 and float(nums[0]).is_integer() and nums[0] < 50:
            cls, boxes = int(nums[0]), [nums[1:5]]
        else:
            boxes = [nums[i:i + 4] for i in range(0, len(nums) - len(nums) % 4, 4)]
        if cls is not None and cls != logo_class:
            continue
        for x1, y1, x2, y2 in boxes:
            if x2 < x1 or y2 < y1:                  # x, y, w, h
                x2, y2 = x1 + x2, y1 + y2
            out.append((x1, y1, x2, y2, 1.0 if conf is None else conf))
    out.sort(key=lambda b: -b[4])                      # most confident first
    return out


def read_page(path, max_w: int = 1280, boxes: bool = False, logo_class: int = 0, max_logos: int = 2):
    """-> (rgb first screen, logo boxes in that image's pixels or None).

    The screenshot is resized to at most max_w wide and cut to the first 4:3 screen so tall
    full-page captures and viewport captures are comparable. When boxes=True the logo boxes
    stored next to the screenshot (yolo_coords.txt / coords.txt) are mapped into the same
    coordinates; boxes below the first screen or smaller than 8 px are dropped."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:                                   # second chance: PIL reads some files OpenCV rejects
        try:
            from PIL import Image, ImageFile
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            img = np.asarray(Image.open(path).convert("RGB"))
        except Exception:
            return None, None
    oh, ow = img.shape[:2]
    s = 1.0
    if ow > max_w:
        s = max_w / ow
        img = cv2.resize(img, (max_w, int(oh * s)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    if h > int(w * 0.75):
        img = img[: int(w * 0.75)]
        h = img.shape[0]
    if not boxes:
        return img, None
    found = None
    for name in ("yolo_coords.txt", "coords.txt"):
        f = Path(path).parent / name
        if f.is_file():
            found = []
            for x1, y1, x2, y2 in _parse_boxes(f, ow, oh, logo_class):
                x1, y1, x2, y2 = (int(round(v * s)) for v in (x1, y1, x2, y2))
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                if x2 - x1 >= 8 and y2 - y1 >= 8:
                    found.append((x1, y1, x2, y2))
            break
    return img, (found[:max_logos] if found else None)


def read_rgb(path, max_w: int = 1280):
    return read_page(path, max_w)[0]


def logo_candidates(rgb, max_n: int = 4):
    """Compact foreground blobs in the top 30% of the page, upper-left first."""
    h, w = rgb.shape[:2]
    band = rgb[: max(8, int(0.30 * h))]
    bg = np.median(band.reshape(-1, 3), axis=0)
    dist = np.abs(band.astype(np.int16) - bg).sum(2)
    mask = (dist > 60).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 15), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    c = []
    for i in range(1, n):
        x, y, bw, bh, _a = stats[i]
        if bw < w * 0.03 or bh < h * 0.025 or bw > w * 0.5 or bh > h * 0.2:
            continue
        if not 0.4 <= bw / bh <= 10:
            continue
        c.append((y + 0.5 * x, (x, y, bw, bh)))
    c.sort(key=lambda t: t[0])
    out = []
    for _, (x, y, bw, bh) in c[:max_n]:
        out.append((max(0, x - 4), max(0, y - 4), min(w, x + bw + 4), min(h, y + bh + 4)))
    return out


def propose(rgb, boxes=None):
    """-> list of (kind, index, (x1, y1, x2, y2)). `boxes`: logo boxes from a detector or the
    dataset; when absent the heuristic blob finder is used."""
    h, w = rgb.shape[:2]
    regs = [("page", 0, (0, 0, w, h)), ("header", 0, (0, 0, w, max(8, int(HEADER_FRAC * h))))]
    if boxes:
        logos = [(max(0, x1 - 4), max(0, y1 - 4), min(w, x2 + 4), min(h, y2 + 4)) for x1, y1, x2, y2 in boxes]
    else:
        logos = logo_candidates(rgb)
    regs += [("logo", i, b) for i, b in enumerate(logos)]
    gy, gx = GRID
    for r in range(gy):
        for c in range(gx):
            regs.append(("tile", r * gx + c,
                         (c * w // gx, r * h // gy, (c + 1) * w // gx, (r + 1) * h // gy)))
    return regs


def layout_signature(rgb):
    """6x8 edge-density and brightness maps: where the page has structure, ignoring what it
    shows. This is the logo- and text-independent last-resort channel."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32)
    e = np.abs(cv2.Laplacian(g, cv2.CV_32F))
    e = cv2.resize(e, (8, 6), interpolation=cv2.INTER_AREA)
    b = cv2.resize(g, (8, 6), interpolation=cv2.INTER_AREA)
    v = np.r_[(e - e.mean()).ravel() / (e.std() + 1e-6), (b - b.mean()).ravel() / (b.std() + 1e-6)]
    return (v / (np.linalg.norm(v) + 1e-6)).astype(np.float32)