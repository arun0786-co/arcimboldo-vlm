# does tiling hide the vegetable cow? part-whole report in small vlms

pilot results, 2026-12-07. tables: results/vlm2_qwen3_tables.md, results/vlm2_qwen25_tables.md,
results/vlm2_qwen3_fine_tables.md (round 2), results/vlm_tables.md and results/pilot_tables.md (round 1).
pre-registration: docs/plan.md (amendment 2026-12-06). full write-up: docs/results.md.

## verdict

tiling lowers whole accuracy on objects made of objects, mainly because plain tiles cut the outline (the primary contrast bounds any extra drop at 0.05; the secondary contrasts reach -0.10 to -0.12, so a larger extra drop is not excluded there; wording corrected 2026-12-13).
once the tiling keeps the outline (a global thumbnail plus tiles, or overlapping tiles), the drop almost
disappears, and the pre-registered test for an extra drop on part-made silhouettes is -0.01 in both vlms
with intervals spanning 0. the tiling claim the project was built around (strong H3) is not supported.
what holds: more, smaller parts help the whole (H1) in encoders and both vlms, and the models answer with
the parts when asked an open question.

## question

an animal silhouette filled with food cutouts, an arcimboldo-style "vegetable cow": does a model report
the whole (cow) or the parts (banana)? high-resolution vlm front ends tile the image so small details
become legible. we asked whether that tiling hurts the global arrangement beyond what it does to a plain
outline.

## stimuli

coco val2017 animal masks (10 classes) filled with coco food cutouts. per silhouette: a solid gray
silhouette, and n = 4, 16, 64, 256 parts in three conditions: arranged (parts fill the outline),
scrambled (the same parts in a disk, so no outline) and conflict (another animal's cutouts as parts).
round 1 used 50 silhouettes (650 stimuli), round 2 used 200 (20 per class, 2600 stimuli), rendered at
448 px.

![contact sheet: one row per silhouette; solid, arranged n = 4 to 256, scrambled, conflict, and arranged
n = 64 at 32 px](contact_sheet.png)

## models and views

- encoders (round 1, cpu): clip vit-b/32 and vit-b/16 (zero-shot), dinov2-small (nearest class centroid).
- vlms: qwen3-vl-2b-instruct (round 1 on mac, bf16; round 2 on rtx 2080 ti, fp16) and
  qwen2.5-vl-3b-instruct (round 2, fp16). 10-way forced choice scored by letter logits, chance 0.10, plus
  an open prompt ("What is in this image? Answer in a few words.", greedy, 20 tokens) scored by word lists.
- views at a visual-token budget T: native (whole image), tile2 (four quarters, T/4 each), tileov
  (overlapping 3/4-side tiles), thumb (whole image at T/5), tile2g (thumb plus the four quarters, T/5
  each), crop (centre). T = 64, 256, 1024.
- intervals: 95% percentile bootstrap over silhouettes, paired. "excess" = (view - base) on arranged minus
  (view - base) on the solid silhouette, per silhouette; negative means the change hurts the part-made
  whole more than the plain outline.

## results

whole accuracy at T = 256, round 2, 200 silhouettes:

| model | cond | n | native | tile2 | tileov | thumb | tile2g |
|---|---|---|---|---|---|---|---|
| qwen3-vl-2b | solid | 0 | 0.53 | 0.32 | 0.53 | 0.55 | 0.55 |
| qwen3-vl-2b | arranged | 16 | 0.34 | 0.12 | 0.29 | 0.34 | 0.34 |
| qwen3-vl-2b | arranged | 64 | 0.46 | 0.20 | 0.41 | 0.43 | 0.41 |
| qwen2.5-vl-3b | solid | 0 | 0.43 | 0.15 | 0.46 | 0.47 | 0.47 |
| qwen2.5-vl-3b | arranged | 16 | 0.12 | 0.15 | 0.20 | 0.23 | 0.23 |
| qwen2.5-vl-3b | arranged | 64 | 0.15 | 0.15 | 0.27 | 0.28 | 0.27 |

scrambled stimuli stay near chance (0.08-0.15) in every view, budget and model.

### H1: smaller parts help the whole (holds)

arranged whole accuracy, n = 256 minus n = 4:

| model | view | difference |
|---|---|---|
| clip-b32 | 224 px | +0.20 [+0.04, +0.36] |
| clip-b16 | 224 px | +0.18 [+0.04, +0.32] |
| dinov2-small | 224 px | +0.16 [+0.00, +0.30] |
| qwen3-vl-2b | native, T = 256 | +0.18 [+0.11, +0.27] |
| qwen2.5-vl-3b | native, T = 256 | +0.10 [+0.04, +0.17] |

part report falls over the same range in the clip models (0.74 -> 0.28, 0.88 -> 0.30). arranged minus
scrambled at n = 256 is +0.40 [+0.32, +0.47] (qwen3) and +0.11 [+0.06, +0.17] (qwen2.5), so the gain comes
from the outline, not from part identity.

### H2: more tokens hurt the part-made whole (mixed)

native, T = 1024 minus T = 64, arranged n = 16, 64, excess over solid: qwen3 -0.01 [-0.07, +0.05] (flat),
qwen2.5 -0.07 [-0.14, -0.01] (predicted direction, upper bound just below 0). more tokens do make the
parts more legible: on conflict stimuli the part-animal choice rises by +0.41 [+0.36, +0.46] (qwen3) and
+0.48 [+0.42, +0.53] (qwen2.5) from T = 64 to 1024, while whole accuracy falls by 0.11 and 0.09. the
encoder version of H2 (binned effective part size) was mixed and is biased toward the binned predictor;
see docs/results.md.

### H3, weak: tiling lowers whole accuracy (replicated for qwen3)

qwen3, arranged n = 16, 64, tile2 minus native: -0.24 [-0.37, -0.11] in round 1 (50 silhouettes) and
-0.23 [-0.31, -0.17] at T = 256 in round 2 (200 silhouettes); solid silhouettes drop by 0.20. for qwen2.5 at T = 256 the weak test is uninformative (at T = 64 plain tiles do lower its arranged accuracy, -0.15 [-0.20, -0.10]; corrected 2026-12-13): its native
arranged accuracy is near chance (0.12-0.15 at n = 16, 64), so tiles cannot lower it (+0.02
[-0.01, +0.05]), while its solid accuracy drops by 0.28.

### H3, strong: an extra drop for part-made silhouettes (not supported)

pre-registered primary test: tile2g minus thumb, T = 256, arranged n = 16, 64, excess over solid. this asks
whether adding four legible quarter tiles to a view that already shows the outline hurts the part-made whole.

| model | arranged | solid | excess (200) | old 50 | new 150 |
|---|---|---|---|---|---|
| qwen3-vl-2b | -0.01 [-0.03, +0.02] | +0.01 [-0.03, +0.04] | -0.01 [-0.05, +0.03] | +0.03 [-0.05, +0.13] | -0.03 [-0.07, +0.02] |
| qwen2.5-vl-3b | -0.01 [-0.04, +0.01] | -0.01 [-0.03, +0.02] | -0.01 [-0.04, +0.03] | -0.01 [-0.07, +0.05] | -0.01 [-0.05, +0.04] |

both intervals span 0 with point estimates near 0, which the plan counts against strong H3; they rule
out an extra drop larger than 0.05. the outline-keeping views explain the round 1 effect: for qwen3 at
T = 256, the change in arranged n = 16, 64 against native is -0.23 [-0.31, -0.17] for plain tiles,
-0.04 [-0.09, +0.01] for overlapping tiles and -0.02 [-0.06, +0.02] for tiles plus thumbnail. the plain-tile excess with 200
silhouettes is -0.03 [-0.12, +0.05] (round 1: -0.06 [-0.22, +0.11]).

### open-ended answers

asked an open question, both models name the parts. at native T = 256, arranged n = 4 / 16 / 64, the
answer names a food in 0.96 / 0.96 / 0.76 of cases for qwen3 and 0.97 / 0.99 / 0.94 for qwen2.5, and the
silhouette animal in 0.03 / 0.04 / 0.23 and 0.00 / 0.00 / 0.01. common qwen3 answers at n = 64 are
"fruit", "broccoli", "oranges", "food". scrambled stimuli almost never get an animal word.

whole-word rate, tile2g minus thumb, arranged n = 16, 64, excess over solid (T = 256): qwen3 +0.02
[-0.03, +0.08], qwen2.5 -0.07 [-0.12, -0.02]. the qwen2.5 value is the one secondary result in the
strong-H3 direction; it is one of about 20 secondary contrasts and qwen3 does not show it, so it is weak
evidence. under plain tiles qwen3 shifts to part words (+0.14 [+0.10, +0.17]) and away from whole words
(-0.13), but solid silhouettes lose more whole words (-0.28), so the excess is positive (+0.14).

### post hoc: a qwen3 dip at exactly 196 tokens (not pre-registered)

qwen3 solid accuracy for the T = 1024 thumbnail was 0.33, against 0.53-0.55 elsewhere. that thumbnail has
196 tokens, a 448 px image, the same size as the render, so it reaches the model unresized. a control
(ada job 118716) ran qwen3 native at 144 to 256 tokens on solid and arranged stimuli:

| tokens | 144 | 169 | 196 | 225 | 256 |
|---|---|---|---|---|---|
| solid | 0.52 | 0.52 | 0.33 | 0.51 | 0.53 |
| arranged n = 16 | 0.34 | 0.33 | 0.31 | 0.34 | 0.34 |
| arranged n = 64 | 0.43 | 0.43 | 0.41 | 0.46 | 0.46 |

solid 196 - 169: -0.19 [-0.25, -0.13]; 225 - 196: +0.18 [+0.12, +0.24]. arranged moves by at most 0.04. the
dip is specific to the plain gray silhouette at the unresized 448 px size and accounts for the odd qwen3
T = 1024 thumb and tile2g excess values (for example tile2g - thumb -0.07 [-0.13, -0.01]), which we do not
interpret. qwen2.5's 196-token thumbnail is 392 px (resized) and shows no dip (solid 0.49). the primary
test uses a 49-token thumbnail and is not affected. the cause was not tested.

## limits

- pilot scale: 200 silhouettes, one stimulus per cell, one seed, one prompt per task.
- two small models from one family; qwen2.5 is near chance on arranged stimuli at native resolution and
  labels 0.55 of native T = 256 stimuli "elephant", which limits what its contrasts can show.
- procedural cutouts with hard edges and gaps at n = 4; no diffusion-rendered or natural arcimboldo images.
- forced choice shows the answer set; the open-ended scoring uses fixed word lists.
- no human baseline; no siglip or other configural encoders.
- the 196-token finding is post hoc and its cause is unknown.

## verdict, by hypothesis

| hypothesis | result |
|---|---|
| H1, smaller parts help the whole | holds in 2 of 3 encoders and both vlms |
| H2, more tokens hurt the part-made whole | mixed: qwen3 flat, qwen2.5 -0.07 [-0.14, -0.01] |
| H3 weak, tiling lowers whole accuracy | replicated for qwen3 (-0.23); qwen2.5 at floor |
| H3 strong, tiling hurts part-made wholes beyond the outline | not supported in either vlm |
| kill criterion | not met, but the tiling claim did not survive the control |
