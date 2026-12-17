"""
Dataset adapters. Everything downstream works on a flat list of `Record`s, so a new
dataset only needs a loader that produces them (or a manifest.csv with the same columns).

    id, path, brand, label, url, host

  label: "phish" or "legit".  brand: the brand the page imitates (phish) or belongs to
  (legit); may be empty for legitimate pages that carry no brand.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from urllib.parse import urlparse

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass
class Record:
    id: str
    path: str
    brand: str
    label: str            # "phish" | "legit"
    url: str = ""
    host: str = ""


def _host(url: str) -> str:
    try:
        return (urlparse(url if "//" in url else "//" + url).hostname or "").lower()
    except ValueError:
        return ""


def save_manifest(recs: list, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(asdict(recs[0]).keys()))
        w.writeheader()
        for r in recs:
            w.writerow(asdict(r))


def load_manifest(path, root=None) -> list:
    """manifest.csv -> records. Relative image paths are resolved against `root`
    (default: the manifest's own folder)."""
    path = Path(path)
    base = Path(root) if root else path.parent
    out = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            p = Path(row["path"])
            p = p if p.is_absolute() else base / p
            url = row.get("url", "")
            out.append(Record(row["id"], str(p), row.get("brand", "") or "",
                              row.get("label", "phish") or "phish", url,
                              row.get("host", "") or _host(url)))
    return out


def load_phishpedia(index_json, root=None) -> list:
    """Phishpedia corpus via the project's artifacts/index.json. `root` re-points the
    absolute paths stored in the index at wherever the corpus lives on this machine."""
    idx = json.load(open(index_json, encoding="utf-8"))
    out = []
    for s in idx:
        if not s.get("has_shot", True):
            continue
        d = Path(root) / s["sample_id"] if root else Path(s["root"])
        out.append(Record(s["sample_id"], str(d / "shot.png"), s["brand"], "phish",
                          s.get("url", ""), s.get("host", "")))
    return out


def load_phishpedia_folder(root) -> list:
    """Read a Phishpedia-style folder directly, no index.json needed.

        <root>/<Brand Name>+<date>/shot.png   (+ info.txt holding the URL, yolo_coords.txt)

    The brand is the part of the folder name before the first '+'. The URL is taken from
    info.txt (first token that looks like a URL) when present."""
    root = Path(root)
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        shot = d / "shot.png"
        if not shot.is_file():
            continue
        brand = d.name.split("+", 1)[0].strip()
        url = ""
        info = d / "info.txt"
        if info.is_file():
            txt = info.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"(https?://\S+)", txt)
            url = m.group(1).strip().strip("'\",") if m else txt.strip().splitlines()[0].strip() if txt.strip() else ""
        out.append(Record(d.name, str(shot), brand, "phish", url, _host(url)))
    return out


def _label_of(text: str):
    t = text.strip().lower()
    if "phish" in t or t in {"1", "malicious", "bad"}:
        return "phish", ""
    if "legit" in t or "benign" in t or t in {"0", "good"}:
        return "legit", ""
    return None, text.strip()          # not a class word: treat it as a brand name


def load_phish360(root) -> list:
    """
    Phish360, best effort. Two layouts are handled:

      * parquet files (Phish360_phish.parquet / Phish360_legit.parquet) with an
        `image_path` column and brand/url/label metadata
      * sample folders <split>/<P12345_brand | L12345_legitimate>/SCREEN-SHOT/screen_shoot.png,
        with the class and brand taken from the folder name (this is what a real copy looks like)

    The public description does not document either layout in full, so run
    `scripts/rp_prepare.py` first: it prints what was actually found (how many pages,
    whether a brand field exists) before anything is trained.
    """
    root = Path(root)
    out = []
    pq = [f for f in sorted(root.rglob("*.parquet"))]
    if pq:
        import pandas as pd
        names = {f.name.lower() for f in pq}
        generic_b = {"phish", "phishing", "unknown", "other", "none", "nan", "legitimate", "legit", "benign", ""}
        want = {"class", "label", "brand", "url", "image_path"}
        hit = {}                                              # remembers which path rule worked

        def resolve(ip):
            ip = str(ip).replace("\\", "/")
            parts = ip.split("/")
            cands = [root / ip, root / "/".join(parts[1:]), Path(ip)]
            if "k" in hit:
                return cands[hit["k"]]
            for k, c in enumerate(cands):
                if c.is_file():
                    hit["k"] = k
                    return c
            return cands[0]

        for f in pq:
            if f.name.lower() == "phish360.parquet" and len(names) > 1:
                continue                                   # the combined file duplicates the two
            import pyarrow.parquet as pqt
            cols = [c for c in pqt.read_schema(f).names if c.lower() in want]   # skip the huge HTML/text columns
            df = pd.read_parquet(f, columns=cols)
            col = {c.lower(): c for c in df.columns}
            for i, row in enumerate(df.itertuples(index=False)):
                get = lambda k: getattr(row, col[k]) if k in col else None
                ip = get("image_path")
                if not ip:
                    continue
                lab = "legit" if "legit" in f.name.lower() else "phish"
                cl = get("class") if "class" in col else get("label")
                if cl is not None:
                    l2, _ = _label_of(str(cl))
                    lab = l2 or lab
                url = str(get("url") or "")
                b = str(get("brand") or "").strip()
                brand = "" if b.lower() in generic_b else b       # 'phish' / 'unknown' mean: brand not known
                out.append(Record(f"{f.stem}:{i}", str(resolve(ip)), brand, lab, url, _host(url)))
        return out

    generic = {"phish", "phishing", "unknown", "other", "none", "legitimate", "legit", "benign"}
    for shots in sorted(p for p in root.rglob("*") if p.is_dir() and p.name.lower() == "screen-shot"):
        sample = shots.parent
        m = re.match(r"^([PpLl])\d+_(.+)$", sample.name)       # P14391_apple / L01089_legitimate
        lab = "phish" if (not m or m.group(1).upper() == "P") else "legit"
        slug = m.group(2) if m else ""
        brand = "" if slug.lower() in generic else slug

        def child_text(prefix):
            for c in sorted(sample.iterdir()):
                if c.name.lower().startswith(prefix):
                    f = c if c.is_file() else next((x for x in sorted(c.rglob("*")) if x.is_file()), None)
                    if f:
                        return f.read_text(errors="replace").strip()
            return ""

        url = child_text("url")
        lt = child_text("label").lower()                       # only used if the folder name is uninformative
        if not m and lt:
            lab = "legit" if ("legit" in lt or "benign" in lt or lt == "0") else "phish"
        for img in sorted(f for f in shots.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXT):
            out.append(Record(f"{sample.parent.name}/{sample.name}", str(img), brand, lab, url, _host(url)))
    return out


def registered_domain(host: str) -> str:
    parts = [p for p in host.lower().split(".") if p]
    if len(parts) <= 2:
        return ".".join(parts)
    if ".".join(parts[-2:]) in {"co.uk", "com.br", "co.jp", "com.au", "co.in", "com.sg", "co.za"}:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])
