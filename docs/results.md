# results

all numbers here are pilot numbers: 50 silhouettes (10 classes x 5), one stimulus per cell, one seed.
full tables: results/pilot_tables.md. raw aggregates: results/pilot_summary.json.

## what ran (2026-12-05)

data, built by `scripts/build_stimuli.py --root data`:

- coco val2017: instances_val2017.json read out of the annotations zip by http range requests (only that
  member is transferred, not the ~240 mb zip), plus 127 images fetched one by one by url (24 mb).
- 650 stimuli at 448: 50 solid + 50 silhouettes x 4 part counts (4, 16, 64, 256) x 3 conditions
  (arranged, scrambled, conflict). contact sheet: docs/contact_sheet.png (checked by eye: outlines are
  intact at every n, scrambled disks look like texture blobs, n = 4 leaves visible gaps).
- photo sanity set: the 40 animal cutouts used as conflict parts, on white, at 448.

models, all on cpu, one process per model so no single job ran past 5 minutes (times are seconds_per_run in results/pilot_summary.json):

```
.venv/bin/python scripts/run_pilot.py --root data --device cpu --models clip-b32 --out outputs/pilot/clip-b32 --summary outputs/pilot/clip-b32/summary.json   # 45 s
.venv/bin/python scripts/run_pilot.py --root data --device cpu --models dinov2-s --out outputs/pilot/dinov2-s --summary outputs/pilot/dinov2-s/summary.json   # 96 s
.venv/bin/python scripts/run_pilot.py --root data --device cpu --models clip-b16 --out outputs/pilot/clip-b16 --summary outputs/pilot/clip-b16/summary.json   # 205 s
.venv/bin/python scripts/merge_runs.py outputs/pilot/clip-b32 outputs/pilot/clip-b16 outputs/pilot/dinov2-s --summary results/pilot_summary.json
.venv/bin/python scripts/report.py results/pilot_summary.json > results/pilot_tables.md
```

- clip-b32, clip-b16: openai weights through transformers (openai/clip-vit-base-patch32, -patch16), the
  same weights open_clip calls ViT-B-32/ViT-B-16 "openai". zero-shot over 10 animals + 5 foods, 3 prompt
  templates averaged.
- dinov2-s: facebook/dinov2-small cls token, nearest class centroid of the gray solid silhouettes
  (leave the test silhouette out). no text, so no part report.
- views: whole image downsampled to 32, 64, 128, 224, 448 (the processor resizes to the model input), and
  tile2 (2x2 tiles of the 448 render, scores averaged).

tests: `.venv/bin/python -m pytest -q` -> 17 passed.

## numbers (pilot)

sanity: photo whole accuracy at 448 is 0.95 (clip-b32), 0.97 (clip-b16), 0.65 (dinov2-s), 40 items.
solid gray silhouettes at the 224 view: 0.54, 0.48, 0.28. chance is 0.10 everywhere.

whole accuracy at the 224 view (arranged / scrambled):

| model | n=4 | n=16 | n=64 | n=256 | solid |
|---|---|---|---|---|---|
| clip-b32 | 0.12 / 0.10 | 0.14 / 0.06 | 0.26 / 0.10 | 0.32 / 0.10 | 0.54 |
| clip-b16 | 0.16 / 0.10 | 0.28 / 0.10 | 0.22 / 0.12 | 0.34 / 0.10 | 0.48 |
| dinov2-s | 0.10 / 0.12 | 0.10 / 0.04 | 0.16 / 0.10 | 0.26 / 0.06 | 0.28 |

part-report rate on arranged stimuli at 224 (food label wins the 15-way choice):

| model | n=4 | n=16 | n=64 | n=256 |
|---|---|---|---|---|
| clip-b32 | 0.74 | 0.62 | 0.48 | 0.28 |
| clip-b16 | 0.88 | 0.82 | 0.64 | 0.30 |

part size at the 448 view in encoder patches (geometric): clip-b32 1.80 / 0.90 / 0.45 / 0.23, clip-b16
3.60 / 1.80 / 0.90 / 0.45, dinov2-s 4.70 / 2.35 / 1.18 / 0.59 for n = 4 / 16 / 64 / 256.

## pre-registered checks (docs/plan.md)

- H1, supported for 2 of 3 models (the plan asked for 2 of 3). arranged whole accuracy at 224, n=256 minus
  n=4, paired over 50 silhouettes, 95% bootstrap: clip-b32 +0.20 [+0.04, +0.36], clip-b16 +0.18
  [+0.04, +0.32], dinov2-s +0.16 [+0.00, +0.30] (lower bound touches 0, so not counted). part report
  falls over the same range: 0.74 -> 0.28 (b32), 0.88 -> 0.30 (b16).
- H2, mixed. variance in arranged whole accuracy over the 20 (n, resolution) cells explained by
  effective part size in half-octave bins vs part count alone vs resolution alone: clip-b32 0.72 / 0.60
  / 0.18, clip-b16 0.61 / 0.79 / 0.11, dinov2-s 0.84 / 0.67 / 0.25. effective size wins for 2 of 3, but
  it has 7 bins against 4 part counts, so it gets more free parameters; this test as written favours it.
  a fair version needs a fitted 1-parameter curve or a held-out resolution.
- H3 (encoder proxy only), mixed. tile2 minus 448 whole accuracy at n = 16 / 64: clip-b16 -0.16 / -0.10,
  clip-b32 +0.02 / -0.14, dinov2-s +0.02 / -0.08. but tiling also drops solid silhouette accuracy
  (clip-b16 0.50 -> 0.20, clip-b32 0.54 -> 0.30, dinov2-s 0.30 -> 0.12), so the proxy mostly shows that
  quarter tiles cut the outline, not that small parts become legible. under tiling the part-report rate
  goes to 0.94-1.00 at n <= 64 for both clip models.

configural index (arranged minus scrambled) is positive in most cells, up to +0.34 [+0.20, +0.48]
(clip-b16, 64 view, n=256), near 0 under tile2. scrambled whole accuracy stays near chance (0.02-0.20),
so the arranged gains come from the outline, not from part identity.

kill criterion: not met. whole accuracy moves with part count and view and the scrambled control stays
at chance. the absolute level is low (arranged at most 0.42), because even plain gray silhouettes are
only 0.28-0.54 in a 10-way choice at the 224 view.

## what did not run, and why

- siglip: not on disk; google/siglip-base-patch16-224 is 813 mb, over the ~500 mb per-repo download
  budget. clip-b16 (already on disk) stands in as the second text model. siglip is the first model to
  add when budget allows; doshi et al. 2025 rank siglip2 among the most configural models.
- open_clip package: not used; the transformers clip classes load the same openai weights, so it would
  only add a dependency.
- qwen3-vl-2b native vs tiles (scripts/vlm_tiling_stub.py): weights are cached and the script imports
  the GATM harness fine (`--help` runs), but the shared heavy lock was held by another job for the whole
  session (since 05:07), and this run was optional. not run.
- mps: not used. every pilot job ran on cpu in under 5 minutes, so none needed the heavy lock.
- human baseline, diffusion-rendered stimuli, open-ended prompts: out of scope for the pilot (plan.md).
