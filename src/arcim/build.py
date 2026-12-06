"""assets (silhouettes and cutouts from coco) and the stimulus set built from them.

assets live in data/assets: masks/<class>_<k>.png (448 normalized silhouettes) and
parts/<class>_<k>.png (rgba cutouts). the stimulus set lives in data/stimuli: one 448 png per stimulus
and manifest.jsonl. lower resolutions are made on the fly at evaluation time.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import coco as C
from . import stimuli as S

N_PARTS = (4, 16, 64, 256)
RESOLUTIONS = (32, 64, 128, 224, 448)


def fetch_assets(root, n_sil=5, n_animal_parts=4, n_food_parts=8, animal_min_area=6000, food_min_area=1500,
                 n_extra_sil=0):
    """pick silhouettes and part cutouts, download only their images, save masks and cutouts.
    animal instances 0..n_sil-1 become silhouettes, the next n_animal_parts become conflict parts, so a
    stimulus never uses its own instance as a part. n_extra_sil more instances after those become
    silhouettes n_sil, n_sil + 1, ..., so adding silhouettes leaves the first ones and the parts as they were."""
    root = Path(root)
    coco = C.Coco(C.fetch_annotations(root / "coco"))
    (root / "assets" / "masks").mkdir(parents=True, exist_ok=True)
    (root / "assets" / "parts").mkdir(parents=True, exist_ok=True)
    index = []
    for name in C.ANIMALS + C.FOODS:
        is_animal = name in C.ANIMALS
        k = n_sil + n_animal_parts + n_extra_sil if is_animal else n_food_parts
        anns = C.select(coco, name, k, min_area=animal_min_area if is_animal else food_min_area)
        if len(anns) < k:
            raise RuntimeError(f"only {len(anns)} clean instances of {name}")
        for i, a in enumerate(anns):
            path = C.fetch_image(coco, a["image_id"], root / "coco" / "val2017")
            m = C.instance_mask(coco, a)
            role, si = asset_role(i, is_animal, n_sil, n_animal_parts)
            if role == "silhouette":
                sil = S.normalize_mask(m)
                Image.fromarray((sil * 255).astype(np.uint8)).save(root / "assets" / "masks" / f"{name}_{si}.png")
            else:
                j = i - n_sil if is_animal else i
                C.cutout(Image.open(path), m, a["bbox"]).save(root / "assets" / "parts" / f"{name}_{j}.png")
            index.append({"class": name, "role": role, "ann_id": a["id"], "image_id": a["image_id"],
                          "file_name": coco.images[a["image_id"]]["file_name"], "area": a["area"]})
    (root / "assets" / "index.json").write_text(json.dumps(index, indent=1))
    return index


def asset_role(i, is_animal, n_sil, n_animal_parts):
    """("silhouette", index) or ("part", None) for the i-th selected instance of a class."""
    if not is_animal:
        return "part", None
    if i < n_sil:
        return "silhouette", i
    if i < n_sil + n_animal_parts:
        return "part", None
    return "silhouette", i - n_animal_parts


def load_mask(root, name, i):
    return np.asarray(Image.open(Path(root) / "assets" / "masks" / f"{name}_{i}.png")) > 127


def load_parts(root, name):
    return [Image.open(p).convert("RGBA") for p in sorted((Path(root) / "assets" / "parts").glob(f"{name}_*.png"))]


def plan(n_sil=5, n_parts=N_PARTS):
    """the list of stimuli. food and conflict class are counterbalanced: silhouette s of class c gets
    food FOODS[(c + s) % 5] and conflict parts from ANIMALS[(c + 1 + s) % 10] (never itself)."""
    rows = []
    for ci, cls in enumerate(C.ANIMALS):
        for s in range(n_sil):
            food = C.FOODS[(ci + s) % len(C.FOODS)]
            other = C.ANIMALS[(ci + 1 + s) % len(C.ANIMALS)]
            base = {"cls": cls, "sil": s}
            rows.append({**base, "cond": "solid", "n": 0, "part_kind": "", "part_label": ""})
            for n in n_parts:
                seed = 1000 * ci + 100 * s + n
                rows.append({**base, "cond": "arranged", "n": n, "part_kind": "food", "part_label": food, "seed": seed})
                rows.append({**base, "cond": "scrambled", "n": n, "part_kind": "food", "part_label": food, "seed": seed})
                rows.append({**base, "cond": "conflict", "n": n, "part_kind": "animal", "part_label": other, "seed": seed})
    for r in rows:
        r["id"] = f"{r['cls']}_{r['sil']}_{r['cond']}_{r['n']}"
    return rows


def render(root, row, parts_cache=None):
    """the 448 image for one plan row, plus its silhouette area and nominal part side."""
    parts_cache = {} if parts_cache is None else parts_cache
    mask = load_mask(root, row["cls"], row["sil"])
    area = int(mask.sum())
    if row["cond"] == "solid":
        return S.solid(mask, (128, 128, 128)), area, 0.0
    label = row["part_label"]
    if label not in parts_cache:
        parts_cache[label] = load_parts(root, label)
    where = S.disk_mask(area) if row["cond"] == "scrambled" else mask
    img = S.pack(where, parts_cache[label], row["n"], seed=row["seed"])
    return img, area, S.part_side(area, row["n"])


def build_stimuli(root, rows):
    root = Path(root)
    out = root / "stimuli"
    out.mkdir(parents=True, exist_ok=True)
    cache = {}
    with open(out / "manifest.jsonl", "w") as f:
        for row in rows:
            img, area, side = render(root, row, cache)
            img.save(out / f"{row['id']}.png")
            f.write(json.dumps({**row, "mask_area": area, "part_side_px": side}) + "\n")
    return out / "manifest.jsonl"
