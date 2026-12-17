# Reproduction run — 2026-11-12

Corpus: Phishpedia phishing corpus at `/Users/harsh/Downloads/phishpedia`, 29,496 pages indexed.
Config: `--brands 24 --ref 4 --query 12`, seeds 0/1/2. Pool 8,345 samples, 45 candidate brands,
deduplicated before splitting. 96 reference / 288 query pages; fusion fit on 144 queries,
evaluated on the other 144. Chance top-1 = 4.2%.

## Ablation (linear fusion head), top-1 per seed

| Config | seed 0 | seed 1 | seed 2 | mean | top-5 mean | paired Δ vs M0 |
|---|---|---|---|---|---|---|
| M0 (Branch A only) | 38.2 | 43.8 | 43.8 | 41.9 | 64.6 | — |
| A+B | 39.6 | 52.1 | 45.8 | **45.8** | **69.9** | +1.4 / +8.3 / +2.1 → **+3.9** |
| A+C | 41.0 | 39.6 | 44.4 | 41.7 | 64.6 | +2.8 / −4.2 / +0.7 → −0.2 |
| A+B+C | 41.7 | 49.3 | 45.1 | 45.4 | 67.1 | +3.5 / +5.5 / +1.3 → **+3.4** |

Tree fusion head is worse on top-1 across the board (33–35% on seed 0) and only competitive on top-5.

## Channel availability

| seed | d_global | logo_sim | emd_vs | alpha_h | css_sim | s_struct | s_appear |
|---|---|---|---|---|---|---|---|
| 0 | 100% | 98% | 100% | 99% | 91% | 99% | 81% |
| 1 | 100% | 99% | 100% | 100% | 88% | 100% | 82% |
| 2 | 100% | 99% | 100% | 100% | 91% | 100% | 83% |

## Derived sets (Table IV)

Held-out brand split: fit on 18 brands (216 queries), evaluated on 6 unseen
(AT&T, DGI, DHL, Itaú, Netflix, Outlook).

| | top-1 |
|---|---|
| fitted brands | 47.2% |
| held-out brands | 62.5% (Δ +15.3) |

Manipulated set (evasion families):

| Condition | top-1 | Δ |
|---|---|---|
| clean | 60.4% | — |
| logo_removal | **27.8%** | **−32.6** |
| logo_perturb (ε=16) | 61.1% | +0.7 |
| colour_shift | 55.6% | −4.9 |
| rescale | 59.0% | −1.4 |

## Agreement with the README

Every headline figure reproduces exactly (A+B+C top-5 differs by 0.2 pt from the
README's 66.9%, which is rounding). The README's own caveats still apply: no benign
class exists, so "flagged" (~50%) is not a false-positive rate; detection is untested
and only brand retrieval is measured.

## Artifacts

- `artifacts/index.json` (regenerated, 29,496 entries)
- `artifacts/run_seed{0,1,2}/results.json`, `run_log.txt`, `heatmaps/`
- `artifacts/derived/derived_results.json`

---

# Benchmark run (open-set + baselines) — 2026-11-12

Command: `run_benchmark.py --brands 24 --ref-only 100 --unseen 6 --ref 16 --query 8
--seeds 0 1 2 --baselines EMD ORB SIFT VGG16 ResNet50`.
Output: `artifacts/benchmark_openset/`. Chance top-1 = 3.3%.

## Baselines under one protocol

480 reference / 192 query pages per seed, 288 queries aggregated.

| Method | Top-1 | 95% CI | Top-5 | s/page | Δ vs Proposed | p |
|---|---|---|---|---|---|---|
| ORB | 35.4 | [29.9, 41.0] | 52.8 | 0.054 | −26.0 | 0.000 |
| SIFT | 38.9 | [33.3, 44.4] | 59.4 | 0.037 | −22.6 | 0.000 |
| EMD | 42.7 | [37.2, 48.3] | 65.6 | 0.142 | −18.8 | 0.000 |
| VGG16 | 50.3 | [44.4, 55.9] | 69.4 | 0.019 | −11.1 | 0.000 |
| ResNet50 | 54.5 | [49.0, 60.1] | 74.0 | 0.010 | −6.9 | 0.011 |
| **Proposed** | **61.5** | [55.9, 66.7] | **80.6** | — | — | — |

Paired permutation test over per-query outcomes. The proposed system beats every
baseline; the margin over frozen ResNet50 is 6.9 pp at p = 0.011.

## Ablation under the harder protocol

| Config | Top-1 | 95% CI | Δ vs M0 | p |
|---|---|---|---|---|
| M0 (A) | 54.5 | [49.0, 60.1] | — | — |
| **A+B** | **64.2** | [58.7, 69.8] | **+9.7** | **0.000** |
| A+C | 53.8 | [48.3, 59.0] | −0.7 | 0.846 |
| B+C | 54.9 | [49.0, 60.4] | +0.3 | 1.000 |
| A+B+C | 61.5 | [55.9, 66.7] | +6.9 | 0.011 |

Consistent with the 24-brand experiment: Branch B carries the gain, Branch C is
neutral (p = 0.85), and adding C on top of A+B costs 2.7 pp.

## Open-set rejection

Unseen brands: 1&1 Ionos, Yahoo!, Comcast, Desjardins, WhatsApp, CIBC.

| | |
|---|---|
| AUROC | **0.622** |
| unseen-brand queries | 144 |
| known queries | 288 |
| rejection rate on unseen | **3.5%** |
| acceptance rate on known | 94.8% |
| known / unknown score median | 0.215 / 0.128 |

The gate separates seen from unseen brands only weakly (0.622 against 0.5 chance) and
at the calibrated threshold rejects 3.5% of unseen-brand queries — i.e. 96.5% of pages
from brands the system has never seen are still confidently mapped to one of the 30
listed brands.

## Deviations from the README's stated protocol

1. **`--ref-only 100` yielded 6, not 100.** The reference list is **30 brands**, not
   the 124 the README describes. After reserving 24 evaluated + 6 unseen brands, only
   6 brands in the deduplicated pool had the 16 unique renderings a reference-only
   brand needs. The "queries compete against 124 candidates" setting is not reachable
   from this corpus — it needs the external reference capture.
2. **HOG baseline could not run.** `cv2.HOGDescriptor` is absent from OpenCV 5.0
   (moved out of the main module), so the run skipped it. Reported table has 5
   baselines, not the 7 the README lists; Triplet also needs a trained head.
3. **3 figures, not 7.** The remaining four depend on detection/benign data that
   does not exist here.

## Bug found and fixed

`scripts/run_benchmark.py:220` unpacked `visual_split` as `us, _, _ = ...`, binding
`us` to the **reference** list. The call passes `n_ref=0`, so `us` was always empty,
`if us:` never fired, and the entire open-set block was skipped silently — the
`--unseen` measurement the README advertises produced nothing, with no error. Changed
to `_, us, _ = ...` so `us` takes the query list.

Identification metrics are byte-identical before and after the fix; only the
previously-absent `openset` block is new. Original file saved alongside the run logs.
