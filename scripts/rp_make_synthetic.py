#!/usr/bin/env python3
"""
SMOKE-TEST DATA ONLY. Draws fictional brands (invented names, logos and domains) so the
region pipeline can be exercised end to end where the real corpus is not available.
Numbers measured on this data say nothing about real phishing pages.

    python scripts/rp_make_synthetic.py --out data/synthetic
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from regionphish.data import Record, save_manifest   # noqa: E402

NAMES = ["Zentro Bank", "Alvera Mail", "Quillo Pay", "Nimbus Drive", "Orbit Shop", "Kestrel Air",
         "Lumen Stream", "Vantor Cloud", "Pexa Telecom", "Haldor Post", "Mirabel Wallet",
         "Tessan Social", "Brightly Tax", "Corvid Market", "Solace Health"]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
W, H = 800, 600


def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except OSError:
        return ImageFont.load_default()


def brand_spec(i, rng):
    return {"name": NAMES[i], "color": tuple(rng.randint(30, 220) for _ in range(3)),
            "shape": ["circle", "square", "triangle", "diamond", "hex"][i % 5],
            "logo_left": i % 2 == 0, "form": (rng.randint(180, 420), rng.randint(190, 260)),
            "header_h": rng.choice([90, 100, 110]), "tint": (i % 3 == 0), "domain": NAMES[i].lower().replace(" ", "-") + ".com"}


def draw_logo(d, spec, x, y, s, jitter=0):
    c = spec["color"]
    box = (x, y, x + s, y + s)
    sh = spec["shape"]
    if sh == "circle":
        d.ellipse(box, fill=c)
    elif sh == "square":
        d.rectangle(box, fill=c)
    elif sh == "triangle":
        d.polygon([(x + s // 2, y), (x, y + s), (x + s, y + s)], fill=c)
    elif sh == "diamond":
        d.polygon([(x + s // 2, y), (x + s, y + s // 2), (x + s // 2, y + s), (x, y + s // 2)], fill=c)
    else:
        d.polygon([(x + s // 4, y), (x + 3 * s // 4, y), (x + s, y + s // 2),
                   (x + 3 * s // 4, y + s), (x + s // 4, y + s), (x, y + s // 2)], fill=c)
    d.text((x + s // 3, y + s // 4), spec["name"][0], fill=(255, 255, 255), font=font(s // 2))


def render(spec, rng, legit: bool):
    base = tuple(int(0.88 * 255 + 0.12 * c) for c in spec["color"]) if spec["tint"] else (255, 255, 255)
    bgc = tuple(max(0, v - rng.randint(0, 6)) for v in base) if legit else tuple(max(0, v - rng.randint(0, 14)) for v in base)
    im = Image.new("RGB", (W, H), bgc)
    d = ImageDraw.Draw(im)
    hh = spec["header_h"] + (0 if legit else rng.randint(-8, 8))
    d.rectangle((0, 0, W, hh), fill=(238, 238, 242))
    show_logo = legit or rng.random() > 0.15
    show_name = legit or rng.random() > 0.30
    s = 54 + (0 if legit else rng.randint(-6, 6))
    lx = 30 if spec["logo_left"] else W // 2 - 140
    ly = (hh - s) // 2
    if show_logo:
        draw_logo(d, spec, lx, ly, s)
    if show_name:
        d.text((lx + s + 14, ly + 8), spec["name"], fill=(40, 40, 40), font=font(30))
    fx, fy = spec["form"]
    j = rng.randint(-5, 5) if legit else rng.randint(-14, 14)
    d.rectangle((fx + j, fy + j, fx + 280 + j, fy + 250 + j), outline=(180, 180, 180), width=2, fill=(255, 255, 255))
    if show_name or legit:
        d.text((fx + 16 + j, fy + 14 + j), "Sign in", fill=(30, 30, 30), font=font(22))
    for k in range(2):
        d.rectangle((fx + 16 + j, fy + 60 + 56 * k + j, fx + 264 + j, fy + 96 + 56 * k + j), outline=(150, 150, 150), width=2)
    d.rectangle((fx + 16 + j, fy + 180 + j, fx + 264 + j, fy + 224 + j), fill=spec["color"])
    if legit:
        d.rectangle((0, H - 50, W, H), fill=(230, 230, 232))
        d.text((30, H - 36), "Privacy   Terms   Help", fill=(90, 90, 90), font=font(14))
    if not legit:
        px = im.load()
        for _ in range(900):
            x, y = rng.randrange(W), rng.randrange(H)
            r, g, b = px[x, y]
            px[x, y] = (max(0, r - 6), max(0, g - 6), max(0, b - 6))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--brands", type=int, default=13)
    ap.add_argument("--phish", type=int, default=70, help="phishing pages per brand (before duplicates)")
    ap.add_argument("--legit", type=int, default=12, help="legitimate pages per brand")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "img").mkdir(parents=True)
    rng = random.Random(a.seed)
    recs = []
    for i in range(a.brands):
        spec = brand_spec(i, rng)
        made = []
        for k in range(a.phish):
            p = out / "img" / f"p_{i}_{k}.png"
            if made and rng.random() < 0.25:                      # exact duplicate of an earlier kit page
                shutil.copy(rng.choice(made), p)
            else:
                render(spec, rng, False).save(p)
                made.append(p)
            host = f"secure-{spec['name'].split()[0].lower()}-{rng.randint(100, 999)}.{rng.choice(['xyz', 'top', 'info'])}"
            recs.append(Record(f"p{i}_{k}", str(Path("img") / p.name), spec["name"], "phish",
                               f"http://{host}/login", host))
        for k in range(a.legit):
            p = out / "img" / f"l_{i}_{k}.png"
            render(spec, rng, True).save(p)
            host = "www." + spec["domain"]
            recs.append(Record(f"l{i}_{k}", str(Path("img") / p.name), spec["name"], "legit",
                               f"https://{host}/signin", host))
    save_manifest(recs, out / "manifest.csv")
    print(f"wrote {len(recs)} records to {out/'manifest.csv'}")


if __name__ == "__main__":
    main()
