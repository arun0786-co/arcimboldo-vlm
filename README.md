# arcimboldo-vlm

part-whole curves for vision encoders and vlms on objects made of objects.

## verdict (pilot, 2026-12-07)

- tiling lowers whole accuracy mainly because plain tiles cut the outline (the secondary contrasts do not rule out an extra drop of up to about 0.1; corrected 2026-12-13). the pre-registered strong-H3 test
  (extra drop for part-made silhouettes when tiles are added to a global thumbnail) is -0.01 [-0.05, +0.03]
  for qwen3-vl-2b and -0.01 [-0.04, +0.03] for qwen2.5-vl-3b: not supported.
- weak H3 (plain tiles lower whole accuracy) replicated for qwen3: -0.23 [-0.31, -0.17] at 256 tokens;
  qwen2.5 is at floor on arranged stimuli, so its weak test says nothing.
- H1 holds: more, smaller parts help the whole in 2 of 3 encoders and both vlms (qwen3 +0.18
  [+0.11, +0.27], qwen2.5 +0.10 [+0.04, +0.17], n = 256 minus n = 4).
- token budget (H2) is mixed: qwen3 flat, qwen2.5 -0.07 [-0.14, -0.01].
- asked an open question, both vlms mostly name the parts (food words in 0.76-0.99 of arranged answers at n <= 64).
- post hoc: qwen3 solid accuracy dips to 0.33 at exactly 196 tokens (the unresized 448 px render); cause
  unknown, primary test unaffected.

short write-up with the contact sheet: [docs/note.md](docs/note.md). full numbers: docs/results.md.

## question

an animal silhouette filled with food cutouts (an arcimboldo-style "vegetable cow"): does the model
report the whole (cow) or the parts (banana)? how does that answer change with the size of the parts
relative to the encoder patch, with input resolution, and with tiling?

## why it matters

high-res vlm front ends tile or crop the image so small details become legible. that should help with
reading text and finding small objects, and hurt whenever the answer lives only in the global
arrangement. these stimuli are a controlled case of the second kind, with a knob (part count) that moves
the parts across the patch scale.

## closest prior work

- Geirhos et al. 2019, texture vs shape cue conflict: https://arxiv.org/abs/1811.12231
- Hemmat et al. 2024, IllusionBench, shapes formed by scene elements, vlms miss them:
  https://arxiv.org/abs/2411.06287
- Doshi, Fel, Konkle, Alvarez 2025, visual anagrams and the configural shape score:
  https://arxiv.org/abs/2507.00493
- Li, Cai, Wang 2025, SemVink / HC-Bench, downscaling to 32-128 px reveals hidden content:
  https://arxiv.org/abs/2506.02803
- Gavrikov et al. 2025, vlm shape bias and prompting: https://arxiv.org/abs/2403.09193
- Baker et al. 2018, cnns ignore scrambled global shape (the scrambled control):
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6306249/
- Ahn, Zelinsky, Lupyan 2021, superordinate-then-basic label training (why coarse-to-fine training is out
  of scope here): https://pmc.ncbi.nlm.nih.gov/articles/PMC8727315

## the gap

prior work shows vlms often miss a global shape made of other stuff and that downscaling can recover it.
not yet measured: (1) whole vs part report as a function of part size in encoder patches and of input
resolution, with parts that are nameable competing objects rather than texture; (2) whether tiling,
which helps reading small details, destroys the whole on these stimuli; (3) a scrambled-parts control in
vlms that separates silhouette use from part-identity priors. no published study of cnns or vlms on
arcimboldo-style stimuli was found in the review's searches, which is "not found", not proof of absence.

## setup

```
uv venv --python 3.12 .venv
uv pip install -p .venv -e ".[dev,models]"
```

## how to run

```
.venv/bin/python scripts/build_stimuli.py --root data          # coco annotations by range request, 127 images, 650 stimuli
.venv/bin/python scripts/contact_sheet.py                       # docs/contact_sheet.png
.venv/bin/python -m pytest -q
for m in clip-b32 clip-b16 dinov2-s; do                        # cpu, under 4 min each
  .venv/bin/python scripts/run_pilot.py --root data --device cpu --models $m --out outputs/pilot/$m --summary outputs/pilot/$m/summary.json
done
.venv/bin/python scripts/merge_runs.py outputs/pilot/clip-b32 outputs/pilot/clip-b16 outputs/pilot/dinov2-s
.venv/bin/python scripts/report.py results/pilot_summary.json > results/pilot_tables.md
```

qwen3-vl-2b native vs 2x2 tiles vs centre crop (heavy, mps, about 33 min for all 650 stimuli; uses
../GATM read-only):

```
.venv/bin/python scripts/vlm_tiling_stub.py --out outputs/vlm/full.jsonl
.venv/bin/python scripts/vlm_report.py outputs/vlm/full.jsonl --summary results/vlm_summary.json > results/vlm_tables.md
```

data (coco annotations, 127 images, rendered stimuli, ~135 mb) lives in `data/` and is not committed.

![example stimuli](docs/contact_sheet.png)

## open problems

anyone is welcome to pick these up.

- the 196-token result is post hoc and its cause is unknown.
- qwen2.5 is the one model with a secondary result in the strong-H3 direction (whole-word rate -0.07 [-0.12, -0.02]); qwen3 does not show it. a larger model family would tell whether it is real.
- everything here uses procedural cutouts with hard edges. diffusion-rendered or natural arcimboldo-style images were not tried.
- no human baseline and no siglip or other configural encoders.

## status

encoder pilot done (pilot numbers, 50 silhouettes): arranged whole accuracy rises from n=4 to n=256
(+0.20 clip-b32, +0.18 clip-b16, +0.16 dinov2-small at the 224 view) while part report falls (0.74 ->
0.28, 0.88 -> 0.30); scrambled parts stay near chance.

qwen3-vl-2b pilot done (650 stimuli, 256 visual tokens per view): native arranged whole accuracy 0.32 ->
0.48 from n=4 to n=256; 2x2 tiles lower it by 0.24 at n = 16, 64, but plain silhouettes also lose 0.18
under tiles, and the extra loss for part-made silhouettes (-0.06) has an interval spanning 0. so tiling
hurts, but mostly because it cuts the outline.

second vlm round on ada (pilot, 200 silhouettes, qwen3-vl-2b and qwen2.5-vl-3b, fp16 on 2080 ti): tiling that
keeps the outline (tiles plus a global thumbnail, or overlapping tiles) removes almost all of the drop
(qwen3 arranged: plain tiles -0.23, tiles plus thumbnail -0.02 vs native at 256 tokens). the pre-registered
strong-H3 test (extra drop for part-made silhouettes when tiles are added to the thumbnail) is -0.01
[-0.05, +0.03] for qwen3 and -0.01 [-0.04, +0.03] for qwen2.5, so strong H3 is not supported. open-ended
answers mostly name the parts (food words in 0.76-0.99 of arranged answers at n <= 64). the token budget
sweep (64 to 1024) is flat for qwen3 and lowers the part-made whole for qwen2.5 (excess -0.07 [-0.14, -0.01]).

ada runs: `jobs/build.sh` (stimuli built on ada) and `jobs/vlm.sh` (arguments go to scripts/vlm_run.py), then
`scripts/vlm_round2_report.py`. siglip has not run. details in docs/results.md, plan and kill criterion in
docs/plan.md, handoff in .bridge/STATUS.md.
