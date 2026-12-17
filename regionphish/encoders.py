"""
Step 2 — turn each region into a bag of patch vectors.

An encoder maps a list of RGB crops to a list of (n_patches, d) L2-normalised arrays.

  handcrafted   numpy/OpenCV only (colour + edge-direction per 8x8 patch). Runs anywhere,
                so the pipeline can be tested offline. Weak: use it for smoke tests only.
  dinov2        frozen DINOv2 ViT-S/14 patch tokens. This is the intended encoder. It needs
                torch and a one-time weight download (torch.hub), so run it on your own
                machine or Colab.
"""

from __future__ import annotations

import cv2
import numpy as np


class HandcraftedEncoder:
    name = "handcrafted"

    def __init__(self, size: int = 48, patch: int = 8):
        self.S, self.P = size, patch

    def _one(self, crop):
        S, P = self.S, self.P
        img = cv2.resize(crop, (S, S), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
        g = lab[..., 0]
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        mag = np.hypot(gx, gy)
        b = np.minimum((np.arctan2(gy, gx) % np.pi) / np.pi * 4, 3.999).astype(int)
        out = []
        for r in range(S // P):
            for c in range(S // P):
                sl = (slice(r * P, (r + 1) * P), slice(c * P, (c + 1) * P))
                m = lab[sl].reshape(-1, 3).mean(0)
                hist = np.bincount(b[sl].ravel(), weights=mag[sl].ravel(), minlength=4)
                out.append(np.r_[(m - 128) / 64, np.log1p(hist) / 6, g[sl].std() / 64])
        X = np.asarray(out, np.float32)
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)

    def encode_many(self, crops, kinds=None):
        return [self._one(c) for c in crops]


# input size (width, height) per region kind; multiples of the 14-px ViT patch
SIZES = {
    "lo": {"page": (112, 112), "header": (112, 112), "logo": (112, 112), "tile": (112, 112)},
    # "hi" keeps each region's shape: the header is a wide strip, logos are letterboxed
    "hi": {"page": (224, 168), "header": (616, 84), "logo": (224, 112), "tile": (140, 112)},
}


def _fit(crop, size, kind):
    W, H = size
    if kind != "logo":
        return cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA)
    h, w = crop.shape[:2]                     # letterbox: keep the logo's proportions
    s = min(W / max(1, w), H / max(1, h))
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    edge = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    canvas = np.empty((H, W, 3), np.uint8)
    canvas[:] = np.median(edge, axis=0).astype(np.uint8)
    y, x = (H - nh) // 2, (W - nw) // 2
    canvas[y:y + nh, x:x + nw] = small
    return canvas


class DinoEncoder:
    name = "dinov2_vits14"

    def __init__(self, device=None, res: str = "hi", batch: int = 32):
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(self.device)
        self.sizes, self.batch = SIZES[res], batch
        self.name = f"dinov2_vits14 ({res}-res)"
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def _run(self, imgs):
        t = self.torch
        x = t.from_numpy(np.stack(imgs)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.mean) / self.std
        with t.no_grad():
            tok = self.model.forward_features(x)["x_norm_patchtokens"]
        return t.nn.functional.normalize(tok, dim=-1).cpu().numpy().astype(np.float32)

    def encode_many(self, crops, kinds=None):
        kinds = kinds or ["tile"] * len(crops)
        out = [None] * len(crops)
        by = {}
        for i, k in enumerate(kinds):           # same kind -> same input size -> one batch
            by.setdefault(k if k in self.sizes else "tile", []).append(i)
        for k, idx in by.items():
            for j in range(0, len(idx), self.batch):
                part = idx[j:j + self.batch]
                tok = self._run([_fit(crops[i], self.sizes[k], k) for i in part])
                for i, tk in zip(part, tok):
                    out[i] = tk
        return out


def make_encoder(name: str, res: str = "hi"):
    if name == "handcrafted":
        return HandcraftedEncoder()
    if name == "dinov2":
        return DinoEncoder(res=res)
    raise ValueError(f"unknown encoder {name!r}: use 'handcrafted' or 'dinov2'")