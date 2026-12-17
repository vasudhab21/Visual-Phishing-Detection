# Region-level architecture (`regionphish/`)

Find the parts of a page -> compare each part with the real brand -> read the text as a backup ->
a small router picks the best clue -> abstain when unsure -> explain with per-region scores.

| Step | File | What it does |
|---|---|---|
| 1 | `regions.py` | header, logo candidates, 3x3 tiles, whole page, layout signature (no trained detector needed) |
| 2 | `encoders.py` | frozen DINOv2 patch vectors (`dinov2`) or a numpy stand-in (`handcrafted`, smoke tests only) |
| 3 | `features.py` | MaxSim region matching, OCR brand-name channel, layout channel -> 6 channels per (page, brand) |
| 4-5 | `router.py` | gated tree router, linear router (ablation), selective + conformal abstention |
|  | `augment.py` | evasion edits; 2 families train the router, 3 are held out for testing |
|  | `data.py`, `dedup.py` | dataset adapters (manifest / Phishpedia / Phish360), duplicate grouping |

## Run it on your data (Phishpedia folder at D:\phishpedia)

Windows, from the project folder:

```bat
pip install -r requirements.txt
run_phishpedia.bat
```

or step by step:

```bat
REM 1. clean: set aside unusable screenshots, group duplicates (nothing else is deleted)
python scripts/rp_clean.py --root "D:/phishpedia" --out data/phishpedia_clean

REM 2. quick check, a few minutes on a laptop
python scripts/rp_run.py --source manifest --manifest data/phishpedia_clean/manifest.csv ^
  --encoder handcrafted --brands 12 --unseen 4 --ref 5 --q-train 4 --q-cal 2 --q-test 4 --seeds 0 --no-ocr ^
  --out artifacts/rp_phishpedia_check

REM 3. main run (GPU/Colab recommended)
python scripts/rp_run.py --source manifest --manifest data/phishpedia_clean/manifest.csv ^
  --encoder dinov2 --brands 12 --unseen 4 --ref 5 --q-train 4 --q-cal 2 --q-test 4 --seeds 0 1 2 --no-ocr ^
  --out artifacts/rp_phishpedia
```

Pick `--brands` / `--ref` / `--q-*` from the table in `data/phishpedia_clean/cleaning_report.md`
("brands each split size supports"). `--brands + --unseen` must not exceed the usable-brand count.

### How duplicates are handled (no page is thrown away)

`rp_clean.py` only removes screenshots that are unreadable, blank, tiny, or byte-identical copies filed
under two different brands. Every other page stays and gets a duplicate `group`. The runner then:

* keeps each group wholly on one side of every split, so a copy can never be in both the
  reference set and the test set (this is what inflated earlier results);
* trains the router on every member of a training group (up to `--train-per-group`, default 5),
  each weighted 1/members, so near-copies add variety without a heavily copied page dominating;
* scores one page per group in calibration and test, so accuracy is counted per distinct page.

`--thresh` sets how strict "duplicate" is (pHash bits allowed to differ, default 4). The report
shows a sweep; check `duplicate_examples.png` to see that the groups really are copies.

Outputs in `--out`: `results.json`, `results.md`, `predictions.csv`, `fig_ablation.png`, `heatmaps/`, `run_log.txt`.

## What was and was not verified

* Verified: the whole pipeline runs end to end and writes all outputs, on **synthetic fictional-brand
  pages** (`scripts/rp_make_synthetic.py`) with the numpy encoder. `artifacts/rp_smoke/` holds that run.
  Those numbers test the code, not the method: they say nothing about real phishing pages.
* Not run: `--encoder dinov2` (needs torch and a weight download), and any real dataset
  (Phish360 / Phishpedia were not reachable from the build environment).
* Logo candidates come from a heuristic, not a trained detector. Add Phishpedia's detector by returning
  extra ("logo", i, box) entries from `regions.propose`.
