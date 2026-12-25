# Scroll Cover

Use a short ink-detection training run to see more distinct, supervised papyrus. This CPU sampler reorders existing 256 × 256 flat training crops before their CT data is read. It favors pixels at least 32 pixels from the crop boundary, where more surrounding texture is available. It leaves the training masks and the full set of crops unchanged.

**With the tutorial’s 5% ink bounding-box gate**, starting with a grid phase and then filling gaps reached **85.31%** of accessible marked ink in the first half of the crops. The original greedy order reached 78.05% and random shuffling reached 73.15%. These are equal-weight averages over five Vesuvius Challenge segments, including data from **EduceLab-Scrolls**.

On **1667**, a sixth segment evaluated after fixing the rule, the same schedule reached **85.50%** in 927 crops. Reaching 80% took **864 crops**, down from 1,002 with the greedy order. A crop counts once even if multiple pixels in it are annotated. These measurements describe exposure to training data. Model accuracy, disk throughput and the legibility of the letters remain untested.

![Ink exposure at a matched budget, and crop counts to reach 80% on each of six segments](paired.svg)

**Without the gate**, keep the default greedy schedule. It reached 87.86% on the original five segments and 87.55% on 1667 at half budget. The new schedule reached 87.63% and 87.51% respectively.

## How to choose the order

For training coordinates on a 128-pixel grid that have already passed the 5% gate, use `--phase-first` with `--coords`, or pass `start_with_phase=True` to `villa_order`. Use the default for mask-only lists or grids aligned only to 32 pixels.

On a half-stride grid, taking every second window horizontally and vertically creates four groups. The first quarter of the schedule follows the groups in descending order of total supervised interior area, with denser crops first within each group. After that quarter, the sampler zeroes the already exposed interior cells in a working copy and greedily fills the gaps. It retains every input row. This combines the early advantage of phase order with the later advantage of gap filling.

| 5% gate | Crops available | Random | Phase | Greedy | Phase first |
|---|---:|---:|---:|---:|---:|
| Five segments, quarter budget | 5,416 | 44.82% | 55.39% | 50.27% | 55.39% |
| Five segments, half budget | 5,416 | 73.15% | 74.54% | 78.05% | 85.31% |
| 1667, quarter budget | 1,855 | 45.15% | 55.65% | 48.97% | 55.65% |
| 1667, half budget | 1,855 | 73.17% | 74.39% | 76.88% | 85.50% |

The first five segments informed the design. The separate check uses one more segment, `1667/w013_20240304141531_2um`. This is a check of the schedule on new annotations, not a held-out model evaluation. The five original segments required 2,528 crops in total to reach 80% separately on each segment, down from 2,845 for greedy.

### Original three-way comparison

![Five segments with random, phase and greedy coverage at a matched crop count](coverage.svg)

## When to use it

Try it for a shortened first pass, a small pilot dataset, or a fixed cap on CT crop reads. With a full pass every ordering visits the same coordinates. Repeatedly taking only a greedy prefix can bias a training distribution. Resume the rest of the permutation or switch back to your standard sampler for subsequent epochs. Keep held-out segments separate.

### Quick start

Use Python 3.13 in an isolated environment. The study used Python 3.13.1 on Windows. Preparing a schedule only requires NumPy, tifffile and imagecodecs. The optional download step uses the Hugging Face client.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python fetch.py data
python schedule.py data/841_supervision_mask.tif order.csv
```

The last command emits 526 rows plus a header. Each row supplies the original zero-based dataset index and the native pixel origin (y, x). Without a coordinate file, indices refer to the row-major mask grid. Right and bottom crops may extend outside the image. Use the loader's existing padding.

For an existing training list, pass `--coords train.csv` with two integer columns y,x and no header in dataset order. Use `--exclude validation.tif` to prevent validation pixels contributing to the score. The loader must also exclude them from the loss. Supply aligned top-left tiled grayscale TIFFs, with tile dimensions divisible by 32, at scale zero. The origin grid must be aligned to 32 pixels. The CT volume itself can remain in Zarr.

### Integrate in a loader

For a single segment of already filtered flat [Villa patches](https://github.com/ScrollPrize/villa/blob/c7de81c8636873ab51e2d16b2b1bedc640914077/vesuvius/src/vesuvius/ink_detection/data/patch_finding_default.py), with one dataset row per patch in the same order, use the returned list as the sampler. Supply the matching validation TIFF if one exists. Do this independently per training segment before interleaving them. The adapter checks the patch fields. Tests use compatible objects. A full Villa training job has yet to be run.

```python
from torch.utils.data import DataLoader
from schedule import villa_order

indices = villa_order(mask_path, training_patches, exclude=validation_path, seed=42)
loader = DataLoader(dataset, sampler=indices[:len(indices)//2], batch_size=2)
```

## Reproduce the comparison

```sh
python masks.py data
python evaluate.py data
python filtered.py data
python figure.py
python compare.py data paired.json
python fetch.py holdout --holdout
python masks.py holdout
python compare.py holdout holdout.json
python paired_figure.py
```

Keep the two data folders separate. [Five-segment results](paired.json) and [sixth-segment results](holdout.json) use direct grid slices to track each cell's first visit. Each array contains supervised coverage at quarter and half budget, marked ink coverage at quarter and half budget (all percentages), and the number of crops to reach 80% of reachable marked ink. The random row averages 32 shuffles. The sixth segment has its own [checksums](holdout-sha256.json).

The [official tutorial](https://scrollprize.org/tutorial5) sets a 256 × 256 spatial window, half stride and a 5% minimum labeled coverage. We compare orders within two *fixed* pools. The first uses all occupied 128 × 128 supervision-cell origins. The second applies the scale-zero default discovery rule on top of those origins, requiring the rectangle bounding the nonzero ink pixels to cover at least 5% of the clipped window. The second pool uses labels during discovery. Neither ranking uses ink labels. No validation split or CT intensities enter this coverage experiment.

The downloader checks ten public TIFFs against [SHA-256 digests](sha256.json). These are the unversioned files on the first segment in the bucket listing for 0009b, 0139, 0500p2 and 841, plus the Paris 4 tutorial segment. [Exact paths](fetch.py) are pinned. This is a convenience sample. The binary ink annotations are incomplete and are used only inside supervision masks. Each TIFF is decoded a tile at a time. The largest plane has 1.66 billion pixels.

**Algorithm.** Each 32 × 32 cell stores the exact number of supervised pixels. A central 192 × 192 region comprises 36 cells. At each step a max heap picks the patch adding the most previously unseen supervised pixels in its center. Old scores are upper bounds, so only the current leader needs to be rescored. Empty-gain patches are retained in a shuffled tail. Cell counts are exact for aligned crops, including partial cells at image edges.

**Comparators.** Random is the mean of 32 shuffles without replacement. Dense ranks individual crops by supervised center pixels. Phase splits the 128-stride grid into four non-overlapping parity classes ordered by total center supervision, then ranks by density within class. Seed 42 fixes ties in the greedy schedule. Each budget rounds down. Each segment has equal weight.

| Pool and budget | Random | Dense | Phase | Greedy |
|---|---:|---:|---:|---:|
| Mask only, half of 11,170 | 73.43% | 73.67% | 77.20% | **87.86%** |
| 5% gate, half of 5,416 | 73.15% | 57.27% | 74.54% | **78.05%** |

Each percentage counts distinct supervised ink pixels reached in at least one crop center, divided by the union reachable in all centers of that pool. This excludes unreachable margins. [All origins](results.json) and [filtered pool](filtered.json) report each metric as quarter-budget percent, half-budget percent, crops needed for 95%, and the reachable pixel count. Suffixes 32 and 0 select the center inset in pixels. Random standard deviations describe seed variability.

**Where it loses.** With the 5% gate at a quarter budget, phase reaches 55.39% of positive interior pixels versus 50.27% for greedy. When every pixel counts equally including borders, phase reaches 99.93% in the mask-only quarter-budget experiment versus 96.53% for greedy. Prefer phase in those settings. No speedup, improvement in detection quality, or additional readable letters is claimed.

## Provenance

This independent, AI-assisted research contribution uses public annotations from [scrollprize/datasets](https://huggingface.co/buckets/scrollprize/datasets). Only software, hashes and aggregate measurements are included. Code is MIT licensed. The [dataset terms and attribution requirements](https://scrollprize.org/data#how-to-cite) remain in force for all source data.

- Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Vesuvius Challenge, 2026.
- Data used in this study include the EduceLab-Scrolls dataset. Parsons, S., Parker, C. S., Chapman, C., Hayashida, M. and Seales, W. B. (2023). [EduceLab-Scrolls. Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). EduceLab, University of Kentucky.
