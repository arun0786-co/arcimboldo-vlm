# plan

pre-registered on 2026-12-05, before any model was run on the full stimulus set. the only model output
seen before this was a 13-stimulus smoke test of the code path (clip b/32 and dinov2-small on the first
cow silhouette), which was used to check the code, not the hypotheses.

## question

when an animal silhouette is filled with nameable objects (food cutouts), does a vision encoder or vlm
report the whole (the animal) or the parts (the food), and how does that depend on part size relative to
the encoder patch, on input resolution and on tiling?

## stimuli

- 10 coco animal classes (cow, horse, sheep, elephant, bear, zebra, giraffe, dog, cat, bird), 5 clean
  silhouettes each from coco val2017 polygons (largest, single polygon, not touching the border).
- parts: cutouts of 5 food classes (banana, apple, orange, broccoli, carrot), 8 instances each, and 4
  extra instances per animal class for the conflict condition.
- a silhouette is split into n cells by k-means on its pixel coordinates; each cell gets one cutout,
  scaled to cover the cell and randomly rotated; the parts layer is clipped to the silhouette, so the
  outline is the same at every n. n = 4, 16, 64, 256.
- conditions: arranged (food parts in the animal silhouette), scrambled (the same parts, angles and
  sizes in a disk of equal area), conflict (cutouts of another animal class in the silhouette), solid
  (gray silhouette, shape only). food and conflict class are counterbalanced across silhouettes.
- rendered at 448, then viewed downsampled to 32, 64, 128, 224, 448, and as 2x2 tiles of the 448 render.
- part size: nominal side sqrt(silhouette area / n) in 448 pixels, converted to encoder patches at the
  model input (geometric) and counting only pixels that carry detail (effective, smaller when the image
  was downsampled below the model input).

## measures

- whole accuracy: 10-way animal argmax equals the silhouette class.
- part-report rate (text models only): for food parts, the 15-way (animals + foods) argmax is the food;
  for conflict parts, the 10-way argmax is the part animal.
- configural index: acc(arranged) - acc(scrambled), paired by silhouette, at the same model, view and n.
- intervals: percentile bootstrap over silhouettes (50 per cell, 2000 resamples).

## hypotheses (from the review, operationalised here)

- H1: whole accuracy on arranged stimuli rises as parts shrink below about one encoder patch, and part
  report falls. test: arranged whole accuracy at n = 256 minus n = 4, at the 224 view, positive with a
  bootstrap interval above 0 for at least 2 of 3 models.
- H2: curves for different resolutions collapse onto one curve when plotted against effective part size
  in patches. test: on the 20 arranged (n, resolution) cells per model, half-octave bins of effective
  part size explain more variance in whole accuracy than part count alone or resolution alone.
- H3: tiling lowers whole accuracy relative to the native view. encoder proxy in this pilot: tile2
  (2x2 tiles, scores averaged) minus the 448 view, negative at n = 16 and 64. the real test is the vlm
  run (qwen3-vl-2b native vs 2x2 tiles vs centre crop at matched tokens), run 2026-12-05: see
  docs/results.md. tiles lower whole accuracy, but solid outlines drop almost as much.

## first experiment

the encoder pilot in scripts/run_pilot.py: clip vit-b/32 and vit-b/16 (openai weights, zero-shot, 3
prompt templates) and dinov2-small (nearest class centroid of gray solid silhouettes, leave one
silhouette out) on 650 stimuli x 6 views, plus a photo sanity set (40 animal cutouts on white).

## kill criterion

drop the project if, across all models, whole accuracy is fully predicted by solid-silhouette accuracy
and is flat in part count, resolution and tiling (nothing beyond Hemmat et al. 2024 and SemVink 2025), or
if the scrambled control is recognised as often as the arranged one (models use only part-identity
priors, the effect is a dataset artifact). also drop if a 2025-2026 paper already reports part-size or
tiling curves on objects made of objects.

## out of scope, on purpose

- coarse-to-fine label training (animal, then cow, then breed): Ahn, Zelinsky and Lupyan (J. Vision 2021)
  already did this and found more robust, more shape-biased models.
- background swapping as training augmentation: Xiao et al. (ICLR 2021) covers it.
- perception illusions (muller-lyer, checker shadow): saturated, and confounded by models recognising the
  famous illusion (Ullman 2024; Shinozaki et al. 2025).
- attribution maps as evidence for whole vs parts: replaced by counterfactual controls (scrambled,
  conflict, solid). PASR's pixel-cell masks are the next step if needed.
- human baseline: not run; "humans see the cow" is assumed, not measured.

## known weaknesses

- procedural cutouts have hard edges, gaps at n = 4 and some plate or bowl pixels inside coco food masks;
  models may fail for low-level reasons. a diffusion-rendered subset (as in Hemmat et al.) is the check.
- forced choice shows the answer set; an open "what is this?" prompt scored for whole vs part words is the
  vlm follow-up.
- 5 silhouettes per class is small; intervals are wide.

## related ideas and projects

- GATM (../GATM): the qwen3-vl-2b v*bench harness used read-only by scripts/vlm_tiling_stub.py, and the
  find vs read thresholds that predict where parts stop being legible. this project is the case where
  zoom should hurt.
- PASR (../PASR): evidence.py pixel-cell masks as a replacement for attribution maps.
- ideas 3 (zoom for detection) and 8 (find vs read) in ideas.txt: the review suggests this becomes a
  robustness section or follow-up to GATM rather than a separate paper.

## amendments

- 2026-12-05, after the pilot: siglip was in the original spec but is not on disk and is over the
  download budget (813 mb), so the pilot used clip-b32, clip-b16 and dinov2-small as listed above. the
  H1 paired test (n=256 minus n=4 at 224) was coded after the run, exactly as defined above; no threshold
  or definition changed. the H2 test as written favours effective size (7 bins vs 4 part counts); the
  next run should replace it with a fitted one-parameter curve or a held-out resolution.
- 2026-12-06, before the second vlm round (written before any of its outputs were seen):
  - stimuli: 20 silhouettes per class (the first 5 unchanged, 15 more coco val2017 instances taken after
    the conflict-part instances, same selection rule), 2600 stimuli. the extra instances are smaller in
    coco, so the old 5 and new 15 are also reported separately.
  - runs on ada (2080 ti, fp16, nonfinite logits recorded). views at budget T (src/arcim/views.py):
    native, tile2 (quarters, T/4 each), tileov (overlapping 3/4-side tiles, T/4 each), thumb (whole at
    T/5), tile2g (thumb + quarters, T/5 each), crop. T = 64, 256, 1024.
  - strong H3, primary test: qwen3-vl-2b, T = 256, arranged n = 16, 64, excess of (tile2g - thumb) over
    the same difference on the solid silhouette, per silhouette, 95% bootstrap over 200 silhouettes.
    strong H3 is supported if the interval is below 0 (adding legible tiles to a view that keeps the
    outline hurts the made-of-parts whole more than the plain outline). an interval spanning 0 with a
    point estimate near 0 counts against it. secondary: the same excess for tile2g, tileov and tile2 vs
    native, the other budgets, the second vlm, and the open-ended whole-word rate.
  - vlm H2 (token budget): native arranged whole accuracy at n = 16, 64, T = 1024 minus T = 64, as an
    excess over the solid change. H1 predicts negative (more tokens make parts bigger in patches).
  - open-ended: neutral prompt "What is in this image? Answer in a few words.", greedy, 20 new tokens,
    scored by word lists in src/arcim/openended.py (whole, part, other animal, any animal word). predicted:
    tile2 raises the part-word rate and lowers the whole-word rate relative to native; tile2g less so.
  - second vlm: qwen2.5-vl-3b-instruct (px 28), same views, if it fits in fp16 without nonfinite logits.
- 2026-12-07, after the second round's outputs were seen (post hoc, not part of the pre-registered tests):
  qwen3 solid accuracy at thumb@1024 (196 tokens, the unresized 448 render) was 0.33 against 0.53-0.55 at
  other budgets. a control ran native at 144/169/196/225/256 tokens on solid and arranged stimuli (job
  118716) to see whether the dip is tied to 196 tokens. it is (results.md); the T = 1024 thumb and tile2g
  contrasts for qwen3 are reported but not interpreted. no pre-registered test or threshold changed.
