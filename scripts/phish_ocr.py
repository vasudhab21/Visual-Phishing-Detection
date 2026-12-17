"""
On-screen text for screenshots, via Apple Vision (tools/ocr, compiled from tools/ocr.swift).

The text is read from exactly the region the image model sees: the first 4:3 screen of the page
(regionphish.regions.read_page), so a tall full-page capture and a viewport capture are treated alike.
Results are cached in cache/ocr.json under the same machine-independent keys as the embeddings.
"""

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "ocr"
CACHE = ROOT / "cache" / "ocr.json"


def _key(path):
    parts = str(path).replace("\\", "/").rstrip("/").split("/")
    return "/".join(parts[-2:])


def first_screen_frac(path):
    try:
        w, h = Image.open(path).size
    except Exception:
        return 1.0
    return min(1.0, 0.75 * w / max(h, 1))


def _run_ocr_fallback(paths):
    """Non-macOS: Apple Vision is unavailable. Use Tesseract if installed, else no text."""
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
    except Exception:
        return {}
    out = {}
    for p in paths:
        try:
            im = Image.open(p).convert("RGB")
            w, h = im.size
            im = im.crop((0, 0, w, max(1, int(h * first_screen_frac(p)))))
            out[p] = pytesseract.image_to_string(im).lower()
        except Exception:
            out[p] = ""
    return out


def run_ocr(paths, batch=400):
    """-> {path: text}; no caching (used for uploads)"""
    if sys.platform != "darwin":
        return _run_ocr_fallback(paths)
    if not TOOL.is_file():
        subprocess.run(["swiftc", "-O", str(ROOT / "tools" / "ocr.swift"), "-o", str(TOOL)], check=True)
    out = {}
    for i in range(0, len(paths), batch):
        part = paths[i:i + batch]
        inp = "".join(f"{p}\t{first_screen_frac(p):.4f}\n" for p in part)
        res = subprocess.run([str(TOOL)], input=inp, capture_output=True, text=True, check=True)
        for line in res.stdout.splitlines():
            try:
                d = json.loads(line)
                out[d["path"]] = d["text"].lower()
            except ValueError:
                continue
    return out


class OcrCache:
    def __init__(self, path=CACHE):
        self.path = Path(path)
        self.d = json.loads(self.path.read_text()) if self.path.is_file() else {}

    def fill(self, paths):
        todo = [p for p in dict.fromkeys(paths) if _key(p) not in self.d]
        if not todo:
            return
        print(f"  OCR {len(todo)} screenshots (cached: {len(self.d)})", flush=True)
        for i in range(0, len(todo), 400):
            got = run_ocr(todo[i:i + 400])
            for p in todo[i:i + 400]:
                self.d[_key(p)] = got.get(p, "")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.d))
            print(f"    {min(i + 400, len(todo))}/{len(todo)}", flush=True)

    def get(self, path):
        return self.d.get(_key(path), "")
