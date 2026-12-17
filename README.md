# Vision-Based Detection of Phishing Websites

End-to-end implementation of the proposed architecture, running on the Phishpedia
phishing corpus. Barshilia, Singh, Singh — Amrita School of Computing.

```
Stage 1  normalisation          224x224 CNN view + Lanczos/ARGB-degraded colour signature
Stage 2  component extraction   shared component set C (logo / block), prominence attributes
Branch A global appearance      Eq. (2)  nearest-reference embedding distance
Branch B webpage visual DNA     Eqs. (3)-(11)  logo / colour-spatial EMD / pHash / CSS
Branch C hierarchy fingerprint  Eq. (12)  visual tree + normalised tree edit distance
Stage 4  fusion                 Eq. (13)  low-capacity g(.)
Stage 5  decision               Eq. (14)  per-brand thresholds + domain consistency
Stage 6  explanation            deception heatmap over per-region contributions
```

## Layout

```
visionphish/
  data.py        dataset reader for the Phishpedia corpus layout
  dedup.py       visual duplicate grouping + leakage-safe splitting
  stages.py      Stage 1 and Stage 2
  branches.py    Branch A, B, C
  decide.py      Stage 4, 5, 6
  pipeline.py    orchestrator, feature tensor, ablation masking
app.py                web UI: upload a screenshot, get a verdict
scripts/
  run_experiment.py   full run: split -> profile -> features -> fuse -> decide -> ablate
  run_derived.py      held-out brand split + manipulated set (Table IV)
  build_model.py      freeze reference profiles + fusion + thresholds -> model.pkl
  predict.py          score ONE page you supply
artifacts/
  index.json          dataset index — NOT in git (15 MB of absolute local paths).
                      Regenerate after cloning:
                        python -c "import sys; sys.path.insert(0,'.'); \
                          from visionphish.data import index_dataset, save_index; \
                          save_index(index_dataset('/path/to/phishpedia'), \
                                     'artifacts/index.json')"
  dupcache_*.json     cached visual duplicate groups
  seed{0,1,2}/        per-seed results, logs, heatmaps
  summary.json        aggregated ablation
```

## Getting started after cloning

The corpus and the built model are deliberately not in the repo — the dataset is 20 GB
and the model is a derived artefact. To reproduce:

```bash
python -m venv .venv && ./.venv/bin/pip install -r requirements.txt
# 1. obtain the Phishpedia phishing corpus (29,496 pages)
#    https://sites.google.com/view/phishpedia-site/home
# 2. index it (see artifacts/index.json note above)
# 3. run the experiment, which builds the dedup cache on first use
./.venv/bin/python scripts/run_experiment.py --brands 24 --ref 16 --query 8
```

The first run spends about 5 minutes on visual deduplication and caches the result.

## Running it

```bash
python scripts/run_experiment.py --brands 24 --ref 4 --query 12 --seed 0
python scripts/run_derived.py    --brands 24 --ref 4 --query 12
```

## The benchmark run (baselines, ablation, figures)

`run_experiment.py` ablates the system against itself. `run_benchmark.py` adds
the three things the paper's evaluation section needs: baselines re-run under
this protocol rather than quoted from other papers, a reference list decoupled
from the evaluated brands, and an open-set split.

```bash
python scripts/run_benchmark.py --index artifacts/index.json \
    --brands 24 --ref-only 100 --unseen 6 --ref 16 --query 8 --seeds 0 1 2 \
    --out artifacts/benchmark

python scripts/make_figures.py artifacts/benchmark/results.json
```

That writes `results.json`, seven figures as PDF and PNG, and `tables.tex` with
the baseline and ablation tables ready to paste into the paper.

**Baselines** (`--baselines`): `EMD`, `HOG`, `ORB`, `SIFT`, `VGG16`, `ResNet50`,
and `Triplet` once a head is trained. These reproduce the *representations* in
Table III, not the original authors' full systems, so the comparison is about
the representation. All of them see one split, one reference list, one machine.

**`--ref-only N`** is the answer to the closed-set objection. A brand needs
`ref + query` unique renderings only if it is going to be queried; a brand that
merely has to be *recognisable* needs reference pages alone. Setting
`--ref-only 100` builds a 124-brand reference list from the same corpus, and
queries then have to win against 124 candidates rather than 24 — strictly
harder, and the realistic setting.

**`--unseen N`** withholds brands from the reference list and queries them
anyway. A system with no reject option maps them to the nearest listed brand and
scores AUROC near 0.5, which is the measurable form of "show it Google and it
confidently says PayPal".

## Growing the reference list beyond the corpus

```bash
pip install playwright && playwright install chromium
python scripts/capture_references.py --out data/references --limit 300
```

Captures real brand pages — sign-in page first, homepage as fallback, at four
viewport widths — into directories laid out exactly like the Phishpedia corpus,
so `index_dataset` reads them unchanged. Logo boxes come from the DOM (an
`<img>` in the masthead, inside a link to the site root, with "logo" in a class
or alt attribute) rather than from pixels, which is why the reference side does
not need a trained detector.

The same script produces the benign set, which is what unblocks every detection
metric:

```bash
python scripts/capture_references.py --tranco tranco.csv --skip 500 \
    --limit 2000 --shots-per-site 1 --no-login --out data/benign
```

This addresses three separate limitations at once: references become legitimate
brand pages rather than phishing pages, a true-negative class exists so
precision/recall/ROC become defined, and the reference list grows past 24.

### Web UI

```bash
python app.py        # http://127.0.0.1:5055
```

Upload a screenshot, optionally paste the URL and the page HTML. Runs the whole
pipeline and shows the verdict, the brand ranking, every branch feature, and the
Stage 6 heatmap. Nothing leaves the machine.

Port 5055 rather than 5000: macOS Control Center (AirPlay Receiver) listens on 5000
and shadows Flask for anything resolving over IPv6. `PORT=xxxx python app.py`
overrides it.

### Scoring a page from the command line

```bash
python scripts/build_model.py --brands 24 --ref 16       # once; use 16 reference pages/brand
python scripts/predict.py --image shot.png --url https://suspect.example/login \
                          --html page.html --heatmap out.png
```

`--url` is what makes a phishing verdict possible at all: phishing here means the
brand on screen disagrees with the domain serving it, which cannot be judged from
pixels alone. `--html` supplies the CSS channel.

**Measured accuracy of `predict.py` on genuinely-novel pages** — 24 pages at pHash
distance >= 12 from every same-brand reference, so no duplicate shortcut exists:

| | |
|---|---|
| top-1 | **58%** (14/24) |
| top-3 | 79% (19/24) |
| chance | 4.2% |

Higher than the benchmark ablation because these pages supply their own HTML, but
built on a weak detector — see below.

Three limits decide how far to trust a verdict:

- **Components come from `heuristic_detector`, not a trained one.** Against the
  corpus's own logo annotations it reaches IoU >= 0.5 on 12% of pages and misses
  entirely on 41%. Install Phishpedia's detector and pass it via
  `stage2(..., detector=)` when accuracy matters.
- **Reference profiles are phishing pages, not legitimate brand pages.** The system
  matches "pages that imitate brand X", which is close to but not the same as
  brand X's real identity.
- **Thresholds are not calibrated against benign traffic** (the benign corpus is not
  installed), so the phish/benign call is indicative. The brand ranking is the
  trustworthy output.

Closed-set: only the brands in the bundle can be recognised, and an unlisted brand is
still mapped to the nearest listed one.

Dependencies: numpy, opencv-python-headless, pillow, scipy, scikit-learn,
beautifulsoup4, torch, torchvision. No detectron2 needed — see below.

## Two things that shape every result

**1. The corpus ships its own detector output.** Each sample directory carries
`yolo_coords.txt` (logo boxes with confidence), `coordinates.txt` (DOM element
boxes), `html.txt`, and on some samples the stylesheets as `0.txt`, `1.txt`, …
Stage 2 reads those, so the pipeline runs without installing detectron2. A
Phishpedia or PhishIntention checkout can be plugged in via `stage2(..., detector=)`
without changing anything downstream.

**2. The corpus is 78% visual duplicates, and `family_id` does not catch it.**
Measured over 6,531 sampled pages across 30 brands: only 1,412 distinct renderings.
Outlook is 89.5% duplicates, Rakuten 97.3%, IRS 94.1%. One Outlook group holds 104
byte-identical copies spread across 146 *different* family ids.

This matters because a naive split puts the same picture in the reference and query
sets, brand retrieval degenerates into finding the identical image, and every method
scores near-perfect. `dedup.py` groups samples by MD5 then by perceptual-hash
Hamming distance (≤6 of 64 bits, within brand, joined transitively) and assigns each
group whole to one side.

**Do not report numbers from this corpus without that step.**

## Results

24 brands, 4 reference + 12 query renderings each, 96 reference / 288 query pages,
fusion fit on half the queries and evaluated on the other half, 3 split seeds.
Chance top-1 is 4.2%.

| Config | Top-1 (mean) | Top-5 | Paired Δ vs M0, per seed |
|---|---|---|---|
| M0 (Branch A only) | 41.9% | 64.6% | — |
| **A+B** | **45.8%** | **69.9%** | +1.4 / +8.3 / +2.1 → **+3.9** |
| A+C | 41.7% | 64.6% | +2.8 / −4.2 / +0.7 → −0.2 |
| A+B+C | 45.4% | 66.9% | +3.5 / +5.6 / +1.4 → **+3.5** |

Absolute spread across seeds is wide, so read the **paired** per-seed deltas: each
seed compares configurations on an identical split, which cancels most of that noise.

### Effect of the fixes

| | Before | After |
|---|---|---|
| CSS channel availability | 3% | **91%** |
| Branch C Δ vs M0 | −3.1, negative in **all 3** seeds | −0.2, **mixed sign** |
| Branch C on top of A+B | −1.7 | −0.5 |
| `s_hier` / `s_struct` fusion weight | +0.147 (weakest) | +0.334 |
| Tree nodes / max depth | 17.3 / 3.48 | 28.4 / 4.19 |

**Branch C went from consistently harmful to statistically neutral.** Its earlier
negative contribution was substantially an artefact of three implementation faults,
not of the idea. Absolute accuracy barely moved — these fixes corrected the
instrumentation, not the headline number.

### Channel diagnostics

Point-biserial correlation with the true-brand label, and the strongest inter-channel
correlation:

| Channel | Label corr. | Note |
|---|---|---|
| `d_global` | −0.191 | distance, so negative is correct; dominant |
| `logo_sim` | +0.154 | strongest Branch-B channel |
| `alpha_h` | +0.149 | |
| `css_sim` | +0.140 | now available on 91% |
| `emd_vs` | +0.083 | **r = −0.60 with `d_global`** |
| `s_struct` | +0.071 | |r| ≤ 0.08 with every other channel |
| `s_appear` | +0.051 | |r| ≤ 0.08 with every other channel |

Two findings worth carrying into the paper:

- **EMD is redundant, not broken.** Its negative fusion weight is explained by an
  r = −0.60 correlation with the global embedding distance: the Fu et al. 2006
  colour-spatial channel measures much what a CNN embedding already measures, and it
  is Branch B's costliest term. It can likely be dropped.
- **Branch C is orthogonal but weak.** `s_struct` and `s_appear` correlate ≤ 0.08
  with every other channel — the hierarchy branch is the only one contributing
  genuinely independent information. It is not redundant; it is under-powered.

## Derived evaluation sets (Table IV)

`scripts/run_derived.py`.

### Manipulated set — evasion families from ref [20]

| Condition | Top-1 | Δ |
|---|---|---|
| clean | 60.4% | — |
| **logo_removal** | **27.8%** | **−32.6** |
| colour_shift | 55.6% | −4.9 |
| rescale | 59.0% | −1.4 |
| logo_perturb (ε=16) | 61.1% | +0.7 |

**Painting out the logo costs more than half the accuracy.** This is exactly the
evasion ref [20] found attackers actually use, and it quantifies the "logo-centric"
weakness Table I attributes to Phishpedia. Branches B and C do not compensate —
which is the strongest argument for making Branch C work, since the hierarchy is the
only signal here that does not depend on the logo.

The mild perturbation at ε=16 does nothing; a stronger or gradient-guided attack
would be needed to probe that family properly.

### Held-out brand split

Fusion fitted on 18 brands, evaluated on 6 it never saw: **62.5%** on held-out brands
versus 47.2% on fitted brands.

Read this as "the fusion does not collapse on unseen targets", not as evidence it
improves. The held-out six (Outlook, Netflix, DHL, AT&T, DGI, Itaú) are simply easier
brands, so the +15.3 gap is a brand-difficulty confound. A proper reading needs
repeated random brand partitions.

## Train/test integrity

Honest accounting of what is and is not properly separated.

### Controlled

- **Visual deduplication with whole-group assignment.** The decisive control on this
  corpus: 78% of it is duplicate renderings, and `family_id` does not catch them.
  Groups are formed by MD5 then perceptual hash and assigned entirely to the
  reference or the query side.
- **Reference and query sets are disjoint by visual group**, not merely by sample id.
- **Fusion is fitted on one half of the queries and evaluated on the other.**
- **Three split seeds**, with paired per-seed deltas reported rather than only means.
- **Per-brand thresholds are calibrated on the fitting half.** They were previously
  calibrated on the evaluation scores and then applied to them. Fixed. The leak moved
  the flag rate (60.9% -> 65.7% for A+B) and left top-1/top-5 bit-identical, since
  those come from `argmax`/`argsort` and never consult a threshold.

### Not controlled — read results with these in view

1. **Branch A is not trained.** It is a frozen ImageNet ResNet-50. The only fitted
   component in the whole system is a 7-feature logistic regression over roughly 144
   positives. "Trained" barely applies.
2. **Hyperparameters were chosen by looking at the evaluation data.** The node-match
   threshold D=26 came from the measured node-Hamming distribution, and `max_nodes`
   and the Stage 2 budgets from tree-depth statistics — all computed on pages that
   overlap the evaluation set. There is no separate tuning split. This is the least
   acknowledged form of overfitting here and it inflates Branch C's apparent recovery.
3. **Deduplication covers only the sampled pool**, about 8,300 of 29,496 pages (~28%).
   `model.pkl` and `predict.py` therefore have references that are *not* deduplicated
   against the whole corpus — demonstrated when a test page turned out byte-identical
   to a reference and scored 0.984.
4. **Brand selection used the full pool.** Brands were kept if they had enough unique
   renderings, counted over data that includes the evaluation half.
5. **The detection task is never trained or tested.** There is no legitimate/benign
   data at all, so every "negative" is a wrong-brand phishing page. The flag rate has
   no true-negative class behind it and is not a false-positive rate.
6. **The effective dataset is small.** 29,496 pages reduce to ~1,412 unique renderings
   in the pool, of which 24 brands x 16 = 384 pages are used, giving 144 evaluation
   queries per seed. Standard error is roughly 4 points.
7. **Seeds share one sample pool**, so the three runs are not independent.

### Verdict

Brand retrieval is reasonably tested: the dedup control is sound and the top-1/top-5
figures survive the threshold fix untouched. Phishing *detection* is not tested at
all. And because hyperparameters were tuned against the same evaluation data, treat
the post-fix Branch C numbers as an upper bound rather than a measurement.

## Caveats

- **Branch A is a frozen ImageNet ResNet-50, not the trained triplet network.**
  Eq. (1) needs two screenshots of the *same website*; this corpus has one page per
  phishing host. `TripletHead` in `branches.py` implements the loss and is ready for
  per-website data. M0 is therefore weaker than the paper's intended M0, which makes
  Branches B and C's job **easier**, not harder.
- **96 evaluation queries per seed.** Standard error is roughly 5 points. No pairwise
  difference here is individually significant.
- **Seeds share one sample pool** (pool seed held fixed so the 5-minute dedup is
  computed once), so the three runs are not fully independent.
- **Closed-set.** Every query's brand is in the reference set. Real deployment is
  open-set and must reject unseen brands.
- **Branch C's negative result is a result about this implementation**, not about
  visual hierarchy as an idea. Containment-based tree construction, a 24-node cap,
  and LCS-based alignment are all choices that could be wrong.

## Deployment fixes applied

The shipped single-screenshot path is different from the corpus-training path: a new
screenshot has no `yolo_coords.txt` or `coordinates.txt`. The deployment path therefore
now uses a multi-scale, multi-candidate logo proposal stage instead of committing to
one contour candidate, and the logo branch embeds all retained candidates before
matching them against the reference logo embeddings. A trained Phishpedia/PhishIntention
detector can still be supplied through the `stage2(..., detector=...)` hook.

The reusable model now defaults to **16 reference pages per brand**, matching the
stronger reference-count experiment rather than the old 5-page bundle.

The shipped predictor also has an **open-set gate**. It is calibrated on the held-out
queries by comparing the true-brand score with the strongest wrong-brand score, so an
unlisted brand is no longer automatically reported as one of the 24 known brands.
This is a rejection gate, not a measured benign false-positive rate; an external
unseen-brand and benign test set is still required for a production claim.

## What to do next

1. **Branch C is orthogonal but under-powered.** It is the only branch contributing
   independent information (|r| ≤ 0.08 with every other channel) and the only one not
   logo-dependent, which the manipulated set shows is the system's real weakness. It
   now needs strengthening, not removal. The residual limit is that 46% of trees are
   still shallow, driven by the 23% of samples with no box annotations at all — those
   need re-rendering to fix, which this corpus cannot support.
2. **Consider dropping `emd_vs`.** r = −0.60 with `d_global`, weakest label
   correlation of Branch B's channels, and by far the most expensive to compute.
3. **Benign set — blocked on disk.** The 29,951-page Phishpedia benign set is 20 GB
   and the machine has 18 GB free. Until it lands, Stage 5 calibrates against
   wrong-brand phishing rather than legitimate pages, so the "flag rate" figures are
   not detection rates and no real false-positive rate exists.
4. **Train Branch A properly** once per-website data exists. Every number here moves
   when M0 gets stronger — and Branch C failing against a *weak* M0 was always the
   more troubling reading.
5. **Repeat the held-out split over several random brand partitions** to remove the
   brand-difficulty confound.
6. **Strengthen the perturbation attack.** ε=16 additive noise does nothing; the
   gradient-guided variants in refs [16] and [19] are the real test.

## Not implemented

- **Step-ReLU gradient masking** (Stage 3/4). It defends a trained model against
  gradient-based attack; with Branch A frozen and untrained there is nothing yet to
  defend, and the ε=16 result shows the current attack is too weak to measure it.
- **Open-set rejection — now measurable, still uncalibrated.** `run_benchmark.py
  --unseen N` withholds brands from the reference list and queries them anyway,
  and `metrics.openset_metrics` reports AUROC and rejection rate against them.
  What is still missing is calibration against *benign* pages: an unseen phishing
  brand and a legitimate page are not the same negative, and only the second
  gives a deployable threshold. Capture the benign set first.

## Component source — the asymmetry that was there

Reference profiles were built from the corpus's ground-truth `yolo_coords.txt`
while uploaded screenshots went through `heuristic_detector`, which reaches
IoU >= 0.5 on 12% of pages. Those two sides are not in the same feature space,
so the similarity between them measured the gap between the two extractors as
much as the gap between the two pages.

`stage2(..., source=)` now makes the choice explicit, `profile_sample` records
which source ran, and `build_feature_tensor` **raises** when the two sides
disagree. `build_model.py --detector` picks the source and stores it in the
bundle; `predict.py` reads it back and says so when a symmetric comparison is
impossible.

For benchmark numbers, annotations on both sides is the right choice and is the
default. For a deployable bundle, build with `--detector heuristic` (or a real
detector) so the reference side is built the same way a query will be.
