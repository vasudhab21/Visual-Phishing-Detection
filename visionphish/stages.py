"""
Stage 1 (normalisation) and Stage 2 (component extraction).

Stage 1 produces the two normalised views every branch reads from:
  * a 224x224 RGB resize, the CNN input
  * a low-resolution square from Lanczos resampling followed by ARGB colour
    degradation, which gives the quantised palette the EMD signature is built on

Stage 2 produces the component set C shared by all three branches. Each component
carries a box, a type, the image patch, and the prominence attributes Branch C needs.

The corpus already ships detector output (yolo_coords.txt) and DOM element boxes
(coordinates.txt), so Stage 2 reads those rather than re-running a detector. A
Phishpedia/PhishIntention checkout can be plugged in instead via `detector=`; the
component contract downstream does not change.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

CNN_SIZE = 224
LOWRES = 64          # side of the square used for the colour signature
CDF = 32             # ARGB colour-degradation factor: channels snapped to CDF steps
NS = 100             # signature truncated to the Ns most frequent degraded colours


# --------------------------------------------------------------------------- #
# Stage 1
# --------------------------------------------------------------------------- #

@dataclass
class Normalised:
    rgb: np.ndarray            # original-resolution RGB, for patch cropping
    cnn: np.ndarray            # 224x224x3 uint8
    lowres: np.ndarray         # LOWRES x LOWRES x 3 uint8, colour-degraded
    signature: np.ndarray      # (n, 6): weight, R, G, B, cx, cy  — all in [0, 1]
    width: int = 0
    height: int = 0


def _degrade(img: np.ndarray, cdf: int = CDF) -> np.ndarray:
    """ARGB colour degradation: snap each channel to a coarse grid of CDF steps."""
    q = (img.astype(np.int32) // cdf) * cdf + cdf // 2
    return np.clip(q, 0, 255).astype(np.uint8)


def build_signature(lowres: np.ndarray, ns: int = NS) -> np.ndarray:
    """
    Colour signature for Eqs. (4)-(8).

    Each distinct degraded colour dc contributes one feature phi = <dc, C_dc>, where
    C_dc is the centroid of the pixels carrying that colour and the weight is its
    pixel frequency. Keeping only the Ns most frequent colours bounds the EMD
    program, which is what makes a full pairwise sweep affordable.
    """
    h, w = lowres.shape[:2]
    flat = lowres.reshape(-1, 3)
    ys, xs = np.mgrid[0:h, 0:w]
    xs = xs.reshape(-1).astype(np.float32) / max(w - 1, 1)
    ys = ys.reshape(-1).astype(np.float32) / max(h - 1, 1)

    keys = (flat[:, 0].astype(np.int64) << 16) | \
           (flat[:, 1].astype(np.int64) << 8) | flat[:, 2].astype(np.int64)
    uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)

    order = np.argsort(-counts)[:ns]
    rows = []
    total = float(len(flat))
    for i in order:
        mask = inv == i
        colour = flat[mask][0].astype(np.float32) / 255.0
        rows.append([counts[i] / total, colour[0], colour[1], colour[2],
                     float(xs[mask].mean()), float(ys[mask].mean())])
    sig = np.asarray(rows, dtype=np.float32)
    if len(sig):
        sig[:, 0] /= sig[:, 0].sum()        # renormalise after truncation
    return sig


def stage1(image_path, lowres: int = LOWRES, ns: int = NS):
    """Render-side normalisation. Returns None when the screenshot will not decode."""
    data = np.fromfile(str(image_path), dtype=np.uint8)
    if data.size == 0:
        return None
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    cnn = cv2.resize(rgb, (CNN_SIZE, CNN_SIZE), interpolation=cv2.INTER_AREA)

    # Lanczos to the low-resolution square, then degrade the palette.
    small = cv2.resize(rgb, (lowres, lowres), interpolation=cv2.INTER_LANCZOS4)
    small = _degrade(small)

    return Normalised(rgb=rgb, cnn=cnn, lowres=small,
                      signature=build_signature(small, ns), width=w, height=h)


# --------------------------------------------------------------------------- #
# Stage 2
# --------------------------------------------------------------------------- #

@dataclass
class Component:
    box: tuple                 # (x1, y1, x2, y2) in original image pixels
    ctype: str                 # logo | input | button | block
    conf: float = 1.0
    patch: np.ndarray | None = None
    area: float = 0.0          # fraction of page area
    cx: float = 0.0            # normalised centre
    cy: float = 0.0
    depth: int = 0             # containment depth, the visual-tree nesting level
    font_size: float = 0.0     # from CSS when available, else 0
    contrast: float = 0.0      # foreground/background contrast proxy
    prominence: float = 0.0

    def key(self) -> tuple:
        return (round(self.box[0]), round(self.box[1]),
                round(self.box[2]), round(self.box[3]))


def _contains(a, b, tol: float = 2.0) -> bool:
    """True when box a contains box b."""
    return (a[0] - tol <= b[0] and a[1] - tol <= b[1] and
            a[2] + tol >= b[2] and a[3] + tol >= b[3])


def _assign_depth(comps: list) -> None:
    """
    Containment depth: how many other components enclose this one.

    This reconstructs the visual nesting structure from geometry alone, which keeps
    Stage 2 working on the 23% of samples with no DOM boxes and the 1.5% with no HTML.
    """
    boxes = [c.box for c in comps]
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
    for i, c in enumerate(comps):
        d = 0
        for j, b in enumerate(boxes):
            if i != j and areas[j] > areas[i] and _contains(b, boxes[i]):
                d += 1
        c.depth = d


def _contrast_of(patch: np.ndarray) -> float:
    """
    Foreground/background contrast proxy.

    Luminance standard deviation over the patch, normalised. A flat region scores
    near 0; text or a logo on a plain ground scores high. Cheap, and it does not
    need CSS, which only 9% of samples carry.
    """
    if patch is None or patch.size == 0:
        return 0.0
    g = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(min(g.std() / 64.0, 1.0))


def stage2(sample, norm: Normalised, max_blocks: int = 120,
           min_area_frac: float = 3e-5, detector=None,
           source: str = "auto") -> list:
    """
    Build the component set C.

    `detector`, if given, is any callable (rgb_image) -> [(x1,y1,x2,y2,conf,type)],
    e.g. a Phishpedia or PhishIntention wrapper.

    `source` makes the component origin an explicit decision rather than a
    consequence of which entry point happened to call this:

        "annotations"  the sample's own yolo_coords.txt / coordinates.txt
        "detector"     the supplied `detector` callable
        "auto"         detector if one was given, else annotations

    This parameter exists because reference profiles were being built from
    corpus annotations while query pages went through `heuristic_detector`,
    which reaches IoU >= 0.5 on 12% of pages. Comparing a clean reference
    against a guessed query is not a similarity measurement -- the two sides
    were not in the same space. Whatever source is chosen, it must be the same
    on both sides; `component_source()` reports which one ran so callers can
    record it and refuse a mismatch.
    """
    if source not in ("auto", "annotations", "detector"):
        raise ValueError(f"unknown component source: {source!r}")
    if source == "detector" and detector is None:
        raise ValueError("source='detector' requires a detector callable")
    use_detector = detector is not None if source == "auto" else source == "detector"
    H, W = norm.height, norm.width
    page_area = float(W * H) or 1.0
    comps: list = []

    def add(box, ctype, conf=1.0):
        x1, y1, x2, y2 = box
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(W), x2), min(float(H), y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            return
        a = (x2 - x1) * (y2 - y1) / page_area
        if a < min_area_frac or a > 1.01:
            return
        patch = norm.rgb[int(y1):int(y2), int(x1):int(x2)]
        comps.append(Component(
            box=(x1, y1, x2, y2), ctype=ctype, conf=conf, patch=patch,
            area=a, cx=(x1 + x2) / 2 / W, cy=(y1 + y2) / 2 / H,
            contrast=_contrast_of(patch)))

    if use_detector:
        for x1, y1, x2, y2, conf, ctype in detector(norm.rgb):
            add((x1, y1, x2, y2), ctype, conf)
    else:
        # Detector output. These boxes were produced at the capture resolution, which
        # is this screenshot's own size, so they need no rescaling.
        for x1, y1, x2, y2, conf in sample.read_logo_boxes():
            add((x1, y1, x2, y2), "logo", conf)

        # DOM element boxes become the structural blocks.
        #
        # They are kept in document order, NOT sorted by area. Sorting by area and
        # truncating to the top N was deleting the hierarchy before Branch C ever saw
        # it: the largest boxes are the shallow ancestors, so the deep descendants
        # were exactly what got cut. Measured on the raw annotations, max containment
        # depth is median 9 and only 7 of 60 pages are genuinely flat -- but the
        # pipeline was producing depth <= 1 on 46% of pages. Document order
        # interleaves ancestors and descendants, so the budget truncates breadth
        # rather than depth.
        els = sample.read_element_boxes()
        seen = set()
        for b in els:
            k = (round(b[0]), round(b[1]), round(b[2]), round(b[3]))
            if k in seen:
                continue
            seen.add(k)
            add(b, "block")
            if sum(1 for c in comps if c.ctype == "block") >= max_blocks:
                break

    _assign_depth(comps)

    # Prominence: dominated by area and depth, per the attribute set in [2].
    # Shallow and large reads as prominent; deep and small does not.
    for c in comps:
        c.prominence = (0.6 * np.sqrt(c.area)
                        + 0.25 / (1.0 + c.depth)
                        + 0.15 * c.contrast)
    comps.sort(key=lambda c: -c.prominence)
    return comps


def component_source(detector=None, source: str = "auto") -> str:
    """Resolve what stage2() would actually use, without running it."""
    if source == "auto":
        return "detector" if detector is not None else "annotations"
    return source


def assert_symmetric(reference_source: str, query_source: str,
                     strict: bool = True) -> None:
    """
    Refuse a comparison between component sets built different ways.

    A reference profile built from ground-truth annotations and a query built
    from a pixel heuristic do not live in the same feature space, and every
    similarity between them is measuring the gap between the two extractors as
    much as the gap between the two pages. Results obtained that way are not
    interpretable, so this fails loudly by default.
    """
    if reference_source == query_source:
        return
    msg = (f"component source mismatch: references were built with "
           f"{reference_source!r} but queries use {query_source!r}. "
           f"These are not comparable -- rebuild one side to match, or pass "
           f"strict=False to proceed with the result explicitly marked "
           f"unreliable.")
    if strict:
        raise RuntimeError(msg)
    import warnings
    warnings.warn(msg, RuntimeWarning, stacklevel=2)


# --------------------------------------------------------------------------- #
# Heuristic detector, for input that carries no annotations
# --------------------------------------------------------------------------- #

def heuristic_detector(rgb: np.ndarray, max_blocks: int = 90,
                       max_logos: int = 5) -> list:
    """
    Pixel-only fallback detector for screenshots without corpus annotations.

    This is deliberately stronger than the old single-pass contour heuristic:
      * structural proposals are generated at several scales;
      * logo proposals are generated independently of the structural boxes;
      * candidate logos are allowed in the upper 60% of the page, not only 45%;
      * overlapping proposals are suppressed with NMS.

    A trained detector (Phishpedia/PhishIntention) can still be supplied through
    `stage2(..., detector=...)`. The fallback is intended to keep the application
    usable when those external model weights are not installed.
    """
    H, W = rgb.shape[:2]
    page = float(H * W) or 1.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # ---- structural blocks -------------------------------------------------
    edges = cv2.Canny(gray, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
    closed = cv2.dilate(edges, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        a = (w * h) / page
        if a < 3e-5 or a > 0.9 or w < 8 or h < 8:
            continue
        boxes.append((float(x), float(y), float(x + w), float(y + h), a))

    # Keep a mixture of large layout regions and smaller content regions.
    boxes.sort(key=lambda b: -b[4])
    boxes = boxes[:max_blocks]
    out = [(b[0], b[1], b[2], b[3], 1.0, "block") for b in boxes]

    # ---- logo proposals ----------------------------------------------------
    # A logo detector should not assume that the logo is one of the edge
    # contours. Generate windows from the image itself at several relative
    # sizes, then rank them by visual "mark-likeness".
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(np.float32) / 255.0
    val = hsv[..., 2].astype(np.float32) / 255.0

    proposals = []
    rel_sizes = (
        (0.05, 0.035), (0.08, 0.045), (0.12, 0.06),
        (0.18, 0.08), (0.26, 0.12), (0.36, 0.16)
    )
    y_max = int(0.60 * H)

    for rw, rh in rel_sizes:
        ww = max(12, int(W * rw))
        hh = max(10, int(H * rh))
        sx = max(8, ww // 2)
        sy = max(8, hh // 2)
        for y1 in range(0, max(1, y_max - hh + 1), sy):
            for x1 in range(0, max(1, W - ww + 1), sx):
                x2, y2 = x1 + ww, y1 + hh
                patch_s = sat[y1:y2, x1:x2]
                patch_v = val[y1:y2, x1:x2]
                patch_g = gray[y1:y2, x1:x2]
                if patch_s.size == 0:
                    continue

                # Logos tend to have local contrast/entropy, but we do not
                # require colour: many wordmarks are monochrome.
                contrast = float(patch_g.std()) / 64.0
                saturation = float(patch_s.mean())
                edge_density = float(
                    cv2.Canny(patch_g, 50, 150).mean() / 255.0
                )
                nonflat = float(np.mean(patch_v < 0.98))
                y_prior = 1.0 - (y1 / max(y_max, 1))

                score = (
                    0.28 * min(contrast, 2.0)
                    + 0.24 * saturation
                    + 0.24 * min(edge_density * 3.0, 1.0)
                    + 0.14 * nonflat
                    + 0.10 * y_prior
                )
                area = (ww * hh) / page
                proposals.append((score, (float(x1), float(y1),
                                          float(x2), float(y2))))

    # Add contour-derived candidates too. This catches logos whose aspect ratio
    # is not represented well by the sliding-window sizes.
    for x1, y1, x2, y2, a in boxes:
        if y1 > 0.60 * H or not (1e-4 < a < 0.12):
            continue
        w, h = x2 - x1, y2 - y1
        if w < 10 or h < 8:
            continue
        sub_s = sat[int(y1):int(y2), int(x1):int(x2)]
        sub_g = gray[int(y1):int(y2), int(x1):int(x2)]
        if sub_s.size == 0:
            continue
        score = (
            0.35 * float(sub_s.mean())
            + 0.35 * min(float(sub_g.std()) / 64.0, 2.0)
            + 0.20 * float(cv2.Canny(sub_g, 50, 150).mean() / 255.0)
            + 0.10 * (1.0 - y1 / max(0.60 * H, 1))
        )
        proposals.append((score, (x1, y1, x2, y2)))

    def iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        ua = (ax2 - ax1) * (ay2 - ay1)
        ub = (bx2 - bx1) * (by2 - by1)
        return inter / max(ua + ub - inter, 1e-9)

    # NMS, retaining multiple plausible logo regions rather than committing to
    # the first saturated contour.
    proposals.sort(key=lambda t: -t[0])
    kept = []
    for score, box in proposals:
        if any(iou(box, old) > 0.35 for _, old in kept):
            continue
        kept.append((score, box))
        if len(kept) >= max_logos:
            break

    for rank, (score, (x1, y1, x2, y2)) in enumerate(kept):
        out.append((x1, y1, x2, y2,
                    float(max(0.05, min(score / 2.0, 0.99))), "logo"))

    return out


def resolve_detector(spec: str):
    """
    Turn a command-line detector spec into (callable_or_None, source_name).

        "annotations"       use the sample's own sidecar files
        "heuristic"         the pixel fallback in this module
        "module:function"   an external detector, e.g. Phishpedia's

    Returning the source name alongside the callable is what lets the caller
    record it in the model bundle, so a later prediction can refuse to run
    against references built a different way.
    """
    if spec in ("annotations", "none", ""):
        return None, "annotations"
    if spec == "heuristic":
        return heuristic_detector, "detector:heuristic"
    if ":" in spec:
        mod, _, fn = spec.partition(":")
        return make_external_detector(mod, fn or "detect"), f"detector:{spec}"
    raise ValueError(
        f"unknown detector spec {spec!r}; expected 'annotations', 'heuristic', "
        f"or 'module:function'")


def make_external_detector(module_name: str, function_name: str = "detect"):
    """
    Load an external logo detector as `module:function`.

    The callable must accept an RGB numpy image and return:
        [(x1, y1, x2, y2, confidence, "logo"), ...]

    This keeps Phishpedia/PhishIntention optional: their model weights are large
    and are intentionally not bundled with this repository.
    """
    import importlib
    fn = getattr(importlib.import_module(module_name), function_name)
    return fn

