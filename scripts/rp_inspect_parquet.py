"""Look inside the Phish360 parquet files (skips the huge HTML column).

    python scripts/rp_inspect_parquet.py "D:/phish360"
"""
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
files = sorted(root.rglob("*.parquet"))
if not files:
    sys.exit(f"no .parquet files under {root}")

for f in files:
    schema = pq.read_schema(f)
    print("=" * 70)
    print(f.name, f"({f.stat().st_size / 1e6:.1f} MB on disk)")
    print("columns:", [(n, str(t)) for n, t in zip(schema.names, schema.types)])
    keep = [c for c in schema.names if "html" not in c.lower() and "text" not in c.lower()]
    df = pd.read_parquet(f, columns=keep)
    print("rows:", len(df))
    for c in df.columns:
        low = c.lower()
        if low in ("class", "label", "brand"):
            vc = df[c].astype(str).value_counts()
            print(f"{c}: {vc.shape[0]} distinct; top 8 -> {dict(vc.head(8))}")
    for c in df.columns:
        if "image" in c.lower() or "path" in c.lower():
            vals = df[c].dropna().head(3).tolist()
            print(f"{c} examples:", [str(v)[:90] for v in vals])
            p0 = str(df[c].dropna().iloc[0]) if df[c].notna().any() else ""
            cand = [Path(p0), root / p0, f.parent / p0]
            hit = next((p for p in cand if p.is_file()), None)
            print(f"   first image resolves on disk: {hit} ({hit.stat().st_size} bytes)" if hit
                  else "   first image NOT found on disk (parquet may hold paths only)")
