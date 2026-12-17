#!/usr/bin/env python3
"""Print what a dataset folder really looks like (folders, file types, sample label/URL contents).
    python scripts/rp_inspect.py "D:/phish360"
"""
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
depth = int(sys.argv[2]) if len(sys.argv) > 2 else 3


def walk(d, lvl):
    kids = sorted(d.iterdir())
    dirs = [k for k in kids if k.is_dir()]
    files = [k for k in kids if k.is_file()]
    ext = Counter(f.suffix.lower() or "(none)" for f in files)
    pad = "  " * lvl
    print(f"{pad}{d.name}/  [{len(dirs)} folders, {len(files)} files {dict(ext)}]")
    for f in files[:3]:
        print(f"{pad}  - {f.name}")
    if lvl < depth:
        for k in dirs[:4]:
            walk(k, lvl + 1)
        if len(dirs) > 4:
            print(f"{pad}  ... {len(dirs) - 4} more folders")


walk(root, 0)
print("\n--- sample contents of Label / URL files ---")
for name in ("label", "url"):
    shown = 0
    for d in root.rglob("*"):
        if d.is_dir() and d.name.lower() == name:
            for f in sorted(d.rglob("*")):
                if f.is_file():
                    print(f"[{name}] {f}\n    {f.read_text(errors='replace')[:200]!r}")
                    shown += 1
                    if shown == 3:
                        break
            if shown == 3:
                break
for f in sorted(root.rglob("*.parquet"))[:3]:
    print(f"[parquet] {f}")
