# arcimboldo-vlm

part-whole curves for vision encoders and vlms on objects made of objects.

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

## status

encoder pilot done (pilot numbers, 50 silhouettes): arranged whole accuracy rises from n=4 to n=256
(+0.20 clip-b32, +0.18 clip-b16, +0.16 dinov2-small at the 224 view) while part report falls (0.74 ->
0.28, 0.88 -> 0.30); scrambled parts stay near chance.

qwen3-vl-2b pilot done (650 stimuli, 256 visual tokens per view): native arranged whole accuracy 0.32 ->
0.48 from n=4 to n=256; 2x2 tiles lower it by 0.24 at n = 16, 64, but plain silhouettes also lose 0.18
under tiles, and the extra loss for part-made silhouettes (-0.06) has an interval spanning 0. so tiling
hurts, but mostly because it cuts the outline. siglip and an outline-keeping tiling control have not run. details in docs/results.md, plan and kill criterion in docs/plan.md, handoff in .bridge/STATUS.md.
