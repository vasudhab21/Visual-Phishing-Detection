"""
Dataset layer for the Phishpedia phishing corpus.

Layout on disk, one directory per sample:

    <Brand>+<YYYY-MM-DD-HH`MM`SS>/
        info.txt            Python dict literal: url, brand, host, tld, ip, sector,
                            asn, country, family_id, phishing_kit, emails
        html.txt            full page HTML
        shot.png            screenshot (resolution varies per sample)
        yolo_coords.txt     detector output: "(x1, y1, x2, y2)\tconfidence" per line
        coordinates.txt     DOM element boxes "(x1, y1, x2, y2)" per line
        all_coordinates.txt same, on some samples
        css_filename.txt    source URL(s) of the stylesheets
        0.txt, 1.txt, ...   the stylesheet contents

Notes that matter downstream:
  * The brand is in the directory name *and* in info.txt; they agree, but the
    directory name is cheaper to read, so the index uses it and verifies a sample.
  * `family_id` identifies the phishing kit. Two samples sharing a family_id are
    near-siblings, so a random split leaks. Splits here are family-aware by default.
  * Screenshot resolution is not constant, so every box must be scaled by the
    actual image size, never by an assumed 1920x1080.
"""

from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterator

BOX_RE = re.compile(r"\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)")


# --------------------------------------------------------------------------- #

@dataclass
class Sample:
    """One phishing page: paths plus the metadata the pipeline needs."""
    sample_id: str
    root: Path
    brand: str
    url: str = ""
    host: str = ""
    tld: str = ""
    sector: str = ""
    family_id: str = ""
    country: str = ""

    # file presence, resolved once at index time
    has_shot: bool = False
    has_html: bool = False
    has_yolo: bool = False
    has_coords: bool = False
    has_css: bool = False
    css_files: list = field(default_factory=list)

    # ---- lazy file accessors ----

    @property
    def shot_path(self) -> Path:
        return self.root / "shot.png"

    def read_html(self) -> str:
        p = self.root / "html.txt"
        if not p.is_file():
            return ""
        try:
            return p.read_text(encoding="utf-8", errors="replace")
        except OSError as e:   # e.g. file blocked by antivirus on Windows
            print(f"      [warn] unreadable {p}: {e}; treated as no HTML", flush=True)
            return ""

    def read_css(self) -> str:
        """Concatenate every stylesheet captured for this page."""
        out = []
        for name in self.css_files:
            p = self.root / name
            if p.is_file():
                try:
                    out.append(p.read_text(encoding="utf-8", errors="replace"))
                except OSError as e:   # e.g. file blocked by antivirus on Windows
                    print(f"      [warn] unreadable {p}: {e}; skipped", flush=True)
        return "\n".join(out)

    def read_logo_boxes(self) -> list:
        """Detector output: [(x1, y1, x2, y2, confidence), ...] sorted by confidence."""
        p = self.root / "yolo_coords.txt"
        if not p.is_file():
            return []
        boxes = []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            m = BOX_RE.search(line)
            if not m:
                continue
            conf = 1.0
            tail = line.split("\t")
            if len(tail) > 1:
                try:
                    conf = float(tail[-1])
                except ValueError:
                    pass
            boxes.append(tuple(float(g) for g in m.groups()) + (conf,))
        boxes.sort(key=lambda b: -b[4])
        return boxes

    def read_element_boxes(self) -> list:
        """DOM element boxes: [(x1, y1, x2, y2), ...]. Degenerate boxes dropped."""
        for name in ("coordinates.txt", "all_coordinates.txt"):
            p = self.root / name
            if not p.is_file():
                continue
            boxes = []
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                m = BOX_RE.search(line)
                if not m:
                    continue
                x1, y1, x2, y2 = (float(g) for g in m.groups())
                if x2 > x1 and y2 > y1:          # zero-area boxes carry no information
                    boxes.append((x1, y1, x2, y2))
            if boxes:
                return boxes
        return []

    def to_dict(self) -> dict:
        d = asdict(self)
        d["root"] = str(self.root)
        return d


# --------------------------------------------------------------------------- #

def _parse_info(path: Path) -> dict:
    """info.txt is a Python dict literal, not JSON (single quotes, None)."""
    if not path.is_file():
        return {}
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return {}
    try:
        val = ast.literal_eval(raw)
        return val if isinstance(val, dict) else {}
    except (ValueError, SyntaxError):
        # Fall back to pulling the fields we actually need.
        out = {}
        for key in ("url", "brand", "host", "tld", "sector", "family_id", "country_code"):
            m = re.search(rf"'{key}'\s*:\s*'([^']*)'", raw)
            if m:
                out[key] = m.group(1)
        return out


def index_dataset(root: str | Path, limit: int | None = None,
                  require_shot: bool = True) -> list:
    """Walk the corpus once and build Sample records."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root not found: {root}")

    samples = []
    names = sorted(d for d in os.listdir(root) if not d.startswith("."))
    for name in names:
        d = root / name
        if not d.is_dir():
            continue

        brand_from_dir = name.split("+")[0].strip()
        info = _parse_info(d / "info.txt")

        try:
            files = set(os.listdir(d))
        except OSError:
            continue

        css_files = sorted(
            f for f in files
            if re.fullmatch(r"\d+\.txt", f) and (d / f).stat().st_size > 0
        )

        s = Sample(
            sample_id=name,
            root=d,
            brand=(info.get("brand") or brand_from_dir).strip(),
            url=info.get("url") or "",
            host=info.get("host") or "",
            tld=info.get("tld") or "",
            sector=info.get("sector") or "",
            family_id=info.get("family_id") or "",
            country=info.get("country_code") or "",
            has_shot="shot.png" in files,
            has_html="html.txt" in files and (d / "html.txt").stat().st_size > 0,
            has_yolo="yolo_coords.txt" in files and (d / "yolo_coords.txt").stat().st_size > 0,
            has_coords=any(f in files for f in ("coordinates.txt", "all_coordinates.txt")),
            has_css=bool(css_files),
            css_files=css_files,
        )
        if require_shot and not s.has_shot:
            continue
        samples.append(s)
        if limit and len(samples) >= limit:
            break
    return samples


def save_index(samples: list, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps([s.to_dict() for s in samples], indent=1), encoding="utf-8")


def load_index(path: str | Path) -> list:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for r in rows:
        r = dict(r)
        r["root"] = Path(r["root"])
        out.append(Sample(**r))
    return out


# --------------------------------------------------------------------------- #

def family_aware_split(samples: list, brands: list, n_ref: int, n_query: int,
                       seed: int = 0) -> tuple:
    """
    Per brand, draw a reference set and a query set that share no phishing kit.

    Samples with the same `family_id` come from one kit and are near-siblings. Letting
    a kit appear on both sides turns brand retrieval into kit re-identification and
    inflates every method, so families are assigned whole to one side or the other.
    """
    import random
    rng = random.Random(seed)
    by_brand = {}
    for s in samples:
        by_brand.setdefault(s.brand, []).append(s)

    ref, query, skipped = [], [], []
    for b in brands:
        pool = by_brand.get(b, [])
        if not pool:
            skipped.append((b, "no samples"))
            continue

        fams = {}
        for s in pool:
            fams.setdefault(s.family_id or f"__solo__{s.sample_id}", []).append(s)
        keys = sorted(fams)
        rng.shuffle(keys)

        r, q = [], []
        for k in keys:
            members = fams[k]
            # Fill the reference side first, then send whole families to the query side.
            if len(r) < n_ref:
                r.extend(members[: n_ref - len(r)])
            elif len(q) < n_query:
                q.extend(members[: n_query - len(q)])
            if len(r) >= n_ref and len(q) >= n_query:
                break

        if len(r) < n_ref or len(q) < n_query:
            skipped.append((b, f"only {len(r)} ref / {len(q)} query after family split"))
            continue
        ref.extend(r)
        query.extend(q)
    return ref, query, skipped
