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
.venv/bin/python scripts/build_stimuli.py --root data          # coco annotations by range request, ~130 images, 650 stimuli
.venv/bin/python scripts/contact_sheet.py                       # docs/contact_sheet.png
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_pilot.py --root data --device mps  # clip b/32, b/16, dinov2-small
.venv/bin/python scripts/report.py results/pilot_summary.json > results/pilot_tables.md
```

`scripts/vlm_tiling_stub.py` (qwen3-vl-2b native vs 2x2 tiles vs centre crop, using ../GATM read-only)
is written but has not been run.

data (coco annotations, ~130 images, rendered stimuli, ~140 mb) lives in `data/` and is not committed.

![example stimuli](docs/contact_sheet.png)

## status

see docs/plan.md (pre-registered hypotheses and kill criterion), docs/results.md (what ran and what did
not) and .bridge/STATUS.md (handoff).
