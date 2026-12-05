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

kill criterion (encoder pilot): not met. whole accuracy moves with part count and view and the scrambled control stays
at chance. the absolute level is low (arranged at most 0.42), because even plain gray silhouettes are
only 0.28-0.54 in a 10-way choice at the 224 view.

## what did not run, and why

- siglip: not on disk; google/siglip-base-patch16-224 is 813 mb, over the ~500 mb per-repo download
  budget. clip-b16 (already on disk) stands in as the second text model. siglip is the first model to
  add when budget allows; doshi et al. 2025 rank siglip2 among the most configural models.
- open_clip package: not used; the transformers clip classes load the same openai weights, so it would
  only add a dependency.
- qwen3-vl-2b: ran later the same day, see the next section.
- mps: not used. every pilot job ran on cpu in under 5 minutes, so none needed the heavy lock.
- human baseline, diffusion-rendered stimuli, open-ended prompts: out of scope for the pilot (plan.md).

## qwen3-vl-2b native vs tiles vs crop (pilot, 2026-12-05)

full tables: results/vlm_tables.md. aggregates: results/vlm_summary.json. raw rows (outputs/vlm/full.jsonl)
are not committed.

```
.venv/bin/python scripts/vlm_tiling_stub.py --limit 20 --out outputs/vlm/limit20.jsonl   # timing check, 59 s
.venv/bin/python scripts/vlm_tiling_stub.py --out outputs/vlm/full.jsonl                  # all 650 stimuli, 1971 s
.venv/bin/python scripts/vlm_report.py outputs/vlm/full.jsonl --summary results/vlm_summary.json > results/vlm_tables.md
```

- Qwen/Qwen3-VL-2B-Instruct, bf16 on mps, under the shared heavy lock and `caffeinate -i`. the GATM
  harness (../GATM/src/gatm/vlm.py: render, score) is imported read-only; GATM is unchanged.
- the first try failed at processor load: the Qwen3-VL video processor needs torchvision, which was not in
  this venv. added torchvision to the models extra (0.29.2 installed next to torch 2.15.0) and reran.
- since --limit 20 is only two cow silhouettes, and the timing check showed about 3 s per stimulus, the run
  used all 650 stimuli (50 silhouettes) instead; 33 min wall.
- 10-way forced choice (option letters A-J for the 10 animals, prompt asks for the whole and to ignore
  what it is made of), scored by the letter logits. every view has 256 visual tokens: native = whole 448
  render at 512x512; tile2 = the four 224 quarters as four images of 64 tokens each, no global view;
  crop = the centre 224x224 at 256 tokens. chance 0.10.

whole accuracy (pilot, 50 silhouettes per cell):

| cond | n | native | tile2 | crop |
|---|---|---|---|---|
| solid | 0 | 0.52 | 0.34 | 0.34 |
| arranged | 4 | 0.32 | 0.08 | 0.10 |
| arranged | 16 | 0.32 | 0.08 | 0.14 |
| arranged | 64 | 0.46 | 0.22 | 0.14 |
| arranged | 256 | 0.48 | 0.18 | 0.22 |
| scrambled | 4-256 | 0.08-0.12 | 0.08-0.12 | 0.10-0.14 |
| conflict | 4 / 256 | 0.06 / 0.48 | 0.00 / 0.22 | 0.00 / 0.18 |

part-animal report on conflict stimuli (the part animal is chosen): native 0.84 / 0.72 / 0.40 / 0.14 for
n = 4 / 16 / 64 / 256; tile2 0.86 / 0.92 / 0.64 / 0.22; crop 0.94 / 0.96 / 0.86 / 0.44.

checks, paired over silhouettes, 95% bootstrap:

- part count (H1 shape) at native: arranged n=256 minus n=4 +0.16 [+0.04, +0.30], same direction as the
  encoders. arranged minus scrambled at n=256: +0.38 [+0.20, +0.54] native, +0.06 [-0.08, +0.20] tile2.
- H3, raw: tile2 minus native on arranged, n = 16 and 64: -0.24 [-0.37, -0.11]; all n: -0.26
  [-0.37, -0.14]. crop minus native: -0.25 [-0.37, -0.13]. scrambled does not move (-0.01, +0.01).
- the confound: tiling also cuts the plain outline. solid silhouettes drop too, tile2 -0.18 [-0.32, -0.04],
  crop -0.18 [-0.32, -0.06]. the excess drop (arranged change minus solid change, per silhouette) is
  -0.06 [-0.22, +0.11] for tile2 at n = 16, 64 and -0.07 [-0.23, +0.08] over all n; crop -0.07
  [-0.23, +0.10]. the point estimate says tiling hurts the made-of-parts version a bit more than the
  plain outline, but the interval spans 0.
- tiling and cropping push the answer toward the parts: part-animal report on conflict at n = 64 rises
  from 0.40 (native) to 0.64 (tile2) and 0.86 (crop).
- label bias: tile2 answers "sheep" on 47% of all stimuli (native: most common answer "cat", 31%). part of
  the tile2 drop may be this default answer on fragments rather than part report.

bearing on H3: the vlm reproduces the encoder proxy with a clearer drop (-0.24 vs -0.16 to +0.02 for the
encoders), and the drop is specific to the arranged outline (scrambled is flat). but as with the proxy,
most of it is explained by tiles and crops cutting the silhouette: solid outlines lose 0.18, and the extra
loss for part-made silhouettes is not distinguishable from 0 with 50 silhouettes. so H3 holds in the
weak sense (tiling lowers whole accuracy on these stimuli) and is not shown in the strong sense (tiling
hurts because it makes the parts legible). the fix is a tiling control that keeps the outline: tiles
plus a global thumbnail, or overlapping tiles, at the same token budget.

kill criterion after the vlm run: not met. qwen3-vl whole accuracy moves with part count (+0.16) and view
(-0.24), and scrambled stays at chance, so it is not fully predicted by solid accuracy and flat. the
tiling part of the claim, though, is so far not separable from solid-outline accuracy.

not run: tiles + global thumbnail control, other token budgets (--tokens), open-ended answers, a second
vlm, more than one seed or prompt.
