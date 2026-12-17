"""Turn the saved HTML in the Phish360 parquet files into screenshots + a manifest.

Use this when the real screenshot files are empty. Brand/label/URL come straight from the
parquet; the picture is made by drawing each saved HTML page in a headless browser.

Safety: the pages are real phishing pages. JavaScript is switched off and every network
request is blocked, so nothing runs and nothing is contacted. Pages therefore look plainer
than the live site (their CSS/images were not saved), which is a known limitation.

    pip install playwright pyarrow
    python -m playwright install chromium
    python scripts/rp_render_phish360.py --root "D:/phish360" --out "D:/phish360_rendered" \
        --per-brand 40 --min-brand 25 --legit 400

Run it from the project folder. It writes <out>/images/... and <out>/manifest.csv, which you
then pass to rp_prepare.py / rp_run.py with --source manifest --manifest <out>/manifest.csv.
It can be stopped and restarted: finished screenshots are skipped.
"""
import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyarrow.parquet as pq

from regionphish.data import Record, _host, save_manifest

GENERIC = {"phish", "phishing", "unknown", "other", "none", "nan", "legitimate", "legit", "benign", ""}


def find(root, name):
    hits = sorted(Path(root).rglob(name))
    if not hits:
        sys.exit(f"{name} not found under {root}")
    return hits[0]


def pick_rows(path, kind, a):
    """Choose which rows to render, using the small columns only."""
    cols = [c for c in pq.read_schema(path).names if c.lower() in {"brand", "url", "image_path", "folder_name", "class"}]
    meta = pq.read_table(path, columns=cols).to_pandas()
    meta.columns = [c.lower() for c in meta.columns]
    rng = random.Random(a.seed)
    chosen = []
    if kind == "phish":
        meta["b"] = meta["brand"].astype(str).str.strip()
        meta = meta[~meta["b"].str.lower().isin(GENERIC)]
        counts = meta["b"].value_counts()
        keep = [b for b, n in counts.items() if n >= a.min_brand]
        print(f"phishing pages with a real brand: {len(meta)}; brands with >= {a.min_brand} pages: {len(keep)}")
        for b in keep:
            idx = list(meta.index[meta["b"] == b])
            rng.shuffle(idx)
            chosen += idx[: a.per_brand]
    else:
        idx = list(meta.index)
        rng.shuffle(idx)
        chosen = idx[: a.legit]
    return meta, set(chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder holding Phish360_phish.parquet and Phish360_legit.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-brand", type=int, default=40)
    ap.add_argument("--min-brand", type=int, default=25, help="skip brands with fewer pages than this")
    ap.add_argument("--legit", type=int, default=400, help="how many legitimate pages to render")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=15000, help="ms per page")
    a = ap.parse_args()

    from playwright.sync_api import sync_playwright

    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    recs, failed = [], 0

    with sync_playwright() as p:
        state = {}

        def start():
            for k in ("ctx", "browser"):
                try:
                    state[k].close()
                except Exception:
                    pass
            state["browser"] = p.chromium.launch(args=["--disable-gpu", "--disable-dev-shm-usage"])
            state["ctx"] = state["browser"].new_context(viewport={"width": 1280, "height": 960},
                                                        java_script_enabled=False)
            state["ctx"].route("**/*", lambda route: route.abort())      # no network at all

        def shoot(html, dest):
            """One fresh page per screenshot, so a crashed page cannot poison the next one."""
            for attempt in (1, 2):
                pg = None
                try:
                    pg = state["ctx"].new_page()
                    pg.set_content(html[:2_000_000], wait_until="commit", timeout=a.timeout)
                    pg.screenshot(path=str(dest), timeout=a.timeout)
                    return
                except Exception:
                    if attempt == 2:
                        raise
                    start()                                        # restart the browser and try once more
                finally:
                    try:
                        if pg:
                            pg.close()
                    except Exception:
                        pass

        start()

        for kind in ("phish", "legit"):
            f = find(a.root, f"Phish360_{kind}.parquet")
            meta, want = pick_rows(f, kind, a)
            print(f"{kind}: rendering {len(want)} pages from {f.name}")
            pf = pq.ParquetFile(f)
            names = {c.lower(): c for c in pf.schema_arrow.names}
            read_cols = [names[k] for k in ("full_html", "url", "image_path", "brand") if k in names]
            pos = 0
            done = 0
            for batch in pf.iter_batches(batch_size=256, columns=read_cols):
                d = batch.to_pydict()
                lower = {k.lower(): v for k, v in d.items()}
                for j in range(batch.num_rows):
                    i = pos + j
                    if i not in want:
                        continue
                    ip = str(lower["image_path"][j]).replace("\\", "/")
                    sample = ip.split("/")[-3] if ip.count("/") >= 2 else f"{kind}{i}"
                    dest = out / "images" / kind / f"{sample}.png"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not (dest.exists() and dest.stat().st_size > 0):
                        try:
                            shoot(lower["full_html"][j] or "", dest)
                        except Exception as e:
                            failed += 1
                            if dest.exists():
                                dest.unlink()
                            print(f"  skipped {sample}: {str(e)[:80]}")
                            continue
                    b = str(lower["brand"][j] or "").strip() if "brand" in lower else ""
                    url = str(lower["url"][j] or "")
                    recs.append(Record(f"{kind}/{sample}", str(dest), "" if b.lower() in GENERIC else b,
                                       kind, url, _host(url)))
                    done += 1
                    if done % 50 == 0:
                        print(f"  {kind}: {done}/{len(want)}")
                pos += batch.num_rows
        try:
            state["browser"].close()
        except Exception:
            pass

    save_manifest(recs, str(out / "manifest.csv"))
    ph = Counter(r.brand for r in recs if r.label == "phish")
    print(f"\nwrote {len(recs)} records ({failed} pages failed) -> {out / 'manifest.csv'}")
    print(f"phishing brands: {len(ph)}; pages per brand (smallest 5): {sorted(ph.values())[:5]}")
    print(f"legitimate pages: {sum(1 for r in recs if r.label == 'legit')}")


if __name__ == "__main__":
    main()
