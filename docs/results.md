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

## second vlm round on ada (pilot, 2026-12-06/07)

pre-registered in docs/plan.md (amendment 2026-12-06) before any output was seen. full tables:
results/vlm2_qwen3_tables.md, results/vlm2_qwen25_tables.md, results/vlm2_qwen3_fine_tables.md; aggregates in the
matching *_summary.json. raw rows (outputs/vlm2/) are not committed.

### what ran

- stimuli: 200 silhouettes (20 per class: the first 5 unchanged plus 15 more coco val2017 instances), 2600
  stimuli, built on ada by `jobs/build.sh` (job 118038, cpu, gnode007, 24 min). coco data on ada: annotations by
  range request (7.3 mb fetched of the 252.9 mb zip) plus 274 images, 71 mb in data/coco; stimuli 316 mb, made
  on ada so nothing large was pushed. md5 lists in data/stimuli_md5.txt and data/assets_md5.txt on ada.
- models: Qwen/Qwen3-VL-2B-Instruct (px 32) and Qwen/Qwen2.5-VL-3B-Instruct (px 28), fp16 on rtx 2080 ti
  (`--constraint=2080ti`, every log prints the gpu name; all were 2080 ti). shared env torch 2.14.1+cu126,
  transformers 5.22.1.
- views at budget T (src/arcim/views.py): native, tile2 (quarters at T/4), tileov (overlapping 3/4-side tiles
  at T/4), thumb (whole at T/5), tile2g (thumb plus quarters at T/5 each, the outline-keeping tiling), crop.
  T = 64, 256, 1024. the processor's token counts matched the expected counts in every row.
- forced choice (10 letters) for all views and budgets; open-ended ("What is in this image? Answer in a few
  words.", greedy, 20 tokens) for native, tile2, thumb, tile2g at all T for qwen3 (plus tileov at 256), and
  at T = 256 only for qwen2.5.

```
ada-connect submit --push jobs/build.sh
ada-connect submit -c 4 jobs/vlm.sh --mode choice --budgets 64,256,1024 --shard i/4 --out outputs/vlm2/qwen3/choice_i.jsonl
ada-connect submit jobs/vlm.sh --mode open --budgets 64,256,1024 --views native,tile2,tileov,thumb,tile2g --views-at "64:native,tile2,thumb,tile2g;1024:native,tile2,thumb,tile2g" --shard i/4 --out outputs/vlm2/qwen3/open_i.jsonl
ada-connect submit jobs/vlm.sh --model Qwen/Qwen2.5-VL-3B-Instruct --mode choice --budgets 64,256,1024 --shard i/4 --out outputs/vlm2/qwen25/choice_i.jsonl :: --model Qwen/Qwen2.5-VL-3B-Instruct --mode open --budgets 256 --views native,tile2,thumb,tile2g --shard j/3 --out outputs/vlm2/qwen25/open_j.jsonl
ada-connect pull results --apply          # then md5sum on ada vs md5 -r here: all 19 files matched
.venv/bin/python scripts/vlm_round2_report.py outputs/vlm2/qwen3/*.jsonl --summary results/vlm2_qwen3_summary.json --mac outputs/vlm/full.jsonl > results/vlm2_qwen3_tables.md
.venv/bin/python scripts/vlm_round2_report.py outputs/vlm2/qwen25/*.jsonl --summary results/vlm2_qwen25_summary.json > results/vlm2_qwen25_tables.md
```

(all vlm jobs were submitted with -c 4; the fine control used `submit -c 4 -t 01:30:00 jobs/vlm.sh --budgets 144,169,196,225,256 --views native --conds solid,arranged --out outputs/vlm2/qwen3_fine/choice.jsonl`. the report commands also pass --note with the job ids; the exact lines are in .bridge/STATUS.md.)

| job | what | node | wall |
|---|---|---|---|
| 118501, 118503, 118505, 118507 | qwen3 choice, shards 0-3 | gnode046, 065, 043, 060 | 28-33 min each |
| 118511, 118513, 118516, 118521 | qwen3 open, shards 0-3 | gnode046, 043, 060, 046 | 63-68 min each |
| 118545 | qwen2.5 choice shard 0 | gnode043 | 47 min |
| 118547, 118562, 118581 | qwen2.5 choice shard 1-3, then open shard 0-2 | gnode060, 046, 046 | 61-75 min each |
| 118716 | qwen3 fine budget control (below) | gnode046 | 8.6 min |

- nonfinite logits: 0 of 46800 choice rows and 0 of 33800 open rows for qwen3; 2 of 46800 choice rows and 0 of
  10400 open rows for qwen2.5 (fp16). the 2 rows are kept; they cannot move any reported number by more than 0.01.
- check against the first run: on the same 650 stimuli and views at T = 256, the ada fp16 qwen3 answers equal
  the mac bf16 answers on 0.97 (native), 0.96 (tile2) and 0.98 (crop) of stimuli, and whole accuracy is the
  same to two decimals (0.27, 0.12, 0.13 over all conditions).

### numbers (pilot, 200 silhouettes, one seed, one prompt)

qwen3-vl-2b whole accuracy at T = 256 (chance 0.10):

| cond | n | native | tile2 | tileov | thumb | tile2g | crop |
|---|---|---|---|---|---|---|---|
| solid | 0 | 0.53 | 0.32 | 0.53 | 0.55 | 0.55 | 0.36 |
| arranged | 4 | 0.32 | 0.13 | 0.26 | 0.33 | 0.29 | 0.13 |
| arranged | 16 | 0.34 | 0.12 | 0.29 | 0.34 | 0.34 | 0.12 |
| arranged | 64 | 0.46 | 0.20 | 0.41 | 0.43 | 0.41 | 0.18 |
| arranged | 256 | 0.50 | 0.23 | 0.46 | 0.50 | 0.50 | 0.28 |
| scrambled | 4-256 | 0.09-0.12 | 0.10-0.12 | 0.10-0.12 | 0.10-0.12 | 0.08-0.12 | 0.10-0.12 |

qwen2.5-vl-3b whole accuracy at T = 256:

| cond | n | native | tile2 | tileov | thumb | tile2g | crop |
|---|---|---|---|---|---|---|---|
| solid | 0 | 0.43 | 0.15 | 0.46 | 0.47 | 0.47 | 0.19 |
| arranged | 4 | 0.12 | 0.14 | 0.20 | 0.23 | 0.20 | 0.13 |
| arranged | 16 | 0.12 | 0.15 | 0.20 | 0.23 | 0.23 | 0.12 |
| arranged | 64 | 0.15 | 0.15 | 0.27 | 0.28 | 0.27 | 0.12 |
| arranged | 256 | 0.22 | 0.13 | 0.34 | 0.40 | 0.41 | 0.12 |

qwen2.5 is weaker on these stimuli: at native T = 256 its arranged accuracy is near chance, and a smaller view
(thumb, 49 tokens) does better than native (256 tokens). its labels lean to "elephant" (0.55 of native@256
answers).

### pre-registered tests

paired over silhouettes, 95% percentile bootstrap. excess = (view - base) on arranged minus (view - base) on
the solid silhouette, per silhouette; negative means the change hurts the part-made whole more than the plain
outline.

**strong H3, primary** (tile2g - thumb, T = 256, arranged n = 16, 64, excess):

| model | arranged | solid | excess (200 sil) | old 50 | new 150 |
|---|---|---|---|---|---|
| qwen3-vl-2b | -0.01 [-0.03, +0.02] | +0.01 [-0.03, +0.04] | -0.01 [-0.05, +0.03] | +0.03 [-0.05, +0.13] | -0.03 [-0.07, +0.02] |
| qwen2.5-vl-3b | -0.01 [-0.04, +0.01] | -0.01 [-0.03, +0.02] | -0.01 [-0.04, +0.03] | -0.01 [-0.07, +0.05] | -0.01 [-0.05, +0.04] |

the interval spans 0 with a point estimate near 0 for both models, which the plan counts against strong H3.
adding four legible quarter tiles to a view that already shows the outline does not lower whole accuracy on
part-made silhouettes (the interval rules out an extra drop larger than 0.05).

secondary H3 contrasts, excess at n = 16, 64 (full list in the tables):

| model | T | tile2 - native | tileov - native | tile2g - native | tile2g - thumb |
|---|---|---|---|---|---|
| qwen3 | 64 | -0.01 [-0.10, +0.07] | -0.05 [-0.11, +0.02] | -0.02 [-0.09, +0.05] | +0.02 [-0.02, +0.07] |
| qwen3 | 256 | -0.03 [-0.12, +0.05] | -0.05 [-0.12, +0.02] | -0.04 [-0.10, +0.02] | -0.01 [-0.05, +0.03] |
| qwen3 | 1024 | -0.05 [-0.12, +0.03] | +0.01 [-0.05, +0.08] | +0.11 [+0.04, +0.18]* | -0.07 [-0.13, -0.01]* |
| qwen2.5 | 64 | +0.16 [+0.09, +0.23] | +0.02 [-0.05, +0.09] | -0.01 [-0.08, +0.04] | +0.01 [-0.03, +0.05] |
| qwen2.5 | 256 | +0.30 [+0.23, +0.37] | +0.07 [+0.00, +0.14] | +0.08 [+0.01, +0.14] | -0.01 [-0.04, +0.03] |
| qwen2.5 | 1024 | +0.21 [+0.14, +0.28] | +0.04 [-0.02, +0.11] | +0.04 [-0.02, +0.11] | +0.01 [-0.02, +0.04] |

\* driven by a solid-only artifact of the qwen3 thumbnail at T = 1024, see the control below; not evidence
for or against H3. the positive qwen2.5 tile2 and crop values are a floor effect: its native arranged accuracy
is already near chance, so tiles can only lower the solid score.

what the outline-keeping controls show (qwen3, T = 256, arranged n = 16, 64): plain tiles lose 0.23
[0.17, 0.31] against native, overlapping tiles 0.04 [-0.01, 0.09], tiles plus thumbnail 0.02 [-0.02, 0.06]. so
almost all of the first round's tiling drop came from cutting the outline. the solid silhouettes drop just as
much under plain tiles (-0.20), and the excess for plain tiles with 200 silhouettes is -0.03 [-0.12, +0.05]
(first round, 50 silhouettes: -0.06 [-0.22, +0.11]).

**vlm H2, token budget** (native, T = 1024 - 64, arranged n = 16, 64, excess over solid; predicted negative):

| model | arranged | solid | excess |
|---|---|---|---|
| qwen3-vl-2b | -0.03 [-0.07, +0.02] | -0.01 [-0.06, +0.04] | -0.01 [-0.07, +0.05] |
| qwen2.5-vl-3b | -0.10 [-0.15, -0.05] | -0.03 [-0.07, +0.03] | -0.07 [-0.14, -0.01] |

qwen3: flat. qwen2.5: in the predicted direction, interval just below 0. more tokens do make the parts more
legible in both models: on conflict stimuli (another animal's cutouts as parts) at n = 16, 64, the
part-animal choice rises by +0.41 [+0.36, +0.46] (qwen3) and +0.48 [+0.42, +0.53] (qwen2.5) from T = 64 to
1024, and whole accuracy falls by 0.11 and 0.09.

**H1 shape and configural check** (T = 256, native): arranged n = 256 minus n = 4: qwen3 +0.18 [+0.11, +0.27],
qwen2.5 +0.10 [+0.04, +0.17]. arranged minus scrambled at n = 256: +0.40 [+0.32, +0.47] and +0.11
[+0.06, +0.17]. scrambled stays at chance for every view, budget and model.

### open-ended answers

scored by word lists (src/arcim/openended.py). the models mostly name the parts: at T = 256, native, arranged
n = 16 / 64, the answer names the food in 0.96 / 0.76 (qwen3) and 0.99 / 0.94 (qwen2.5) of cases, and names the
silhouette animal in 0.04 / 0.23 and 0.00 / 0.01. common qwen3 answers at n = 64 are "fruit", "broccoli",
"oranges", "food"; scrambled stimuli almost never get an animal word (at most 0.03).

whole-word rate, view minus base, arranged n = 16, 64 (T = 256):

| model | contrast | arranged | solid | excess |
|---|---|---|---|---|
| qwen3 | tile2 - native | -0.13 [-0.17, -0.10] | -0.28 [-0.34, -0.21] | +0.14 [+0.08, +0.21] |
| qwen3 | tile2g - native | -0.03 [-0.06, +0.00] | -0.03 [-0.09, +0.03] | +0.00 [-0.06, +0.07] |
| qwen3 | tile2g - thumb | -0.09 [-0.12, -0.06] | -0.10 [-0.15, -0.06] | +0.02 [-0.03, +0.08] |
| qwen2.5 | tile2 - native | -0.00 [-0.01, +0.00] | -0.26 [-0.32, -0.19] | +0.25 [+0.19, +0.32] |
| qwen2.5 | tile2g - native | +0.04 [+0.02, +0.06] | +0.01 [-0.04, +0.07] | +0.02 [-0.03, +0.07] |
| qwen2.5 | tile2g - thumb | -0.07 [-0.10, -0.04] | -0.01 [-0.04, +0.03] | -0.07 [-0.12, -0.02] |

part-word rate on arranged n = 16, 64, view minus native at T = 256: qwen3 tile2 +0.14 [+0.10, +0.17], tile2g
+0.12 [+0.09, +0.15], thumb -0.30 [-0.35, -0.25]; qwen2.5 tile2 +0.01 [-0.01, +0.03] (already 0.97 at native),
tile2g -0.12 [-0.16, -0.09], thumb -0.49 [-0.55, -0.44].

the prediction (tile2 raises part words and lowers whole words, tile2g less so) holds for qwen3 in raw rates,
but the whole-word drop under tile2 is smaller than the solid drop, so it is not an excess. the one secondary
result in the strong-H3 direction is qwen2.5 open-ended tile2g - thumb: adding tiles to the thumbnail lowers
the whole-word rate on arranged by 0.07 with no solid change. this is one of about 20 secondary contrasts and
was not replicated by qwen3 (+0.02), so it is weak evidence.

### control: the qwen3 thumbnail at T = 1024 (not pre-registered)

qwen3 solid accuracy for thumb@1024 was 0.33, against 0.53-0.55 for thumb at 64 and 256 and for native at all
budgets. thumb@1024 has 196 tokens, a 448 px image, which is exactly the render size, so the stimulus reaches
the model unresized; the tile2g@1024 thumbnail is the same image. job 118716 ran qwen3 native on solid and
arranged stimuli at 144, 169, 196, 225 and 256 tokens (384 to 512 px):

| tokens | 144 | 169 | 196 | 225 | 256 |
|---|---|---|---|---|---|
| solid | 0.52 | 0.52 | 0.33 | 0.51 | 0.53 |
| arranged n=16 | 0.34 | 0.33 | 0.31 | 0.34 | 0.34 |
| arranged n=64 | 0.43 | 0.43 | 0.41 | 0.46 | 0.46 |

solid 196 - 169: -0.19 [-0.25, -0.13]; 225 - 196: +0.18 [+0.12, +0.24]; arranged n = 16, 64 moves by at most
0.04. so the dip is specific to the plain gray silhouette at the unresized 448 px size, and it is the source
of the T = 1024 thumb and tile2g excess values marked * above. the cause was not tested further. qwen2.5's
196-token thumbnail is 392 px (resized) and shows no dip (solid 0.49). the primary test at T = 256 uses a
49-token (224 px) thumbnail and is not affected.

### verdict after round 2

- H3 weak sense (plain tiling lowers whole accuracy): replicated for qwen3 with 200 silhouettes (-0.23).
- H3 strong sense (an extra drop for part-made silhouettes beyond the solid-silhouette drop): not supported.
  the pre-registered test gives -0.01 [-0.05, +0.03] (qwen3) and -0.01 [-0.04, +0.03] (qwen2.5); the
  outline-keeping tilings (tile2g, tileov) remove almost all of the drop. the round 1 tiling effect was the
  outline being cut.
- vlm H2 (more tokens hurt the part-made whole beyond solid): qwen3 flat, qwen2.5 -0.07 [-0.14, -0.01]. mixed.
- H1 shape (more, smaller parts help the whole): holds in both vlms.
- kill criterion: not met (whole accuracy depends on part count and scrambled stays at chance), but the
  tiling claim, the part the project was built around, did not survive the control.

### not run

- other prompts or seeds; human baseline; diffusion-rendered stimuli; siglip encoders.
- open-ended qwen2.5 at T = 64 and 1024, and tileov open-ended at T = 64 and 1024 for both models.
- a cause for the 448 px solid dip (antialiasing of the gray edge vs exact-size input).
