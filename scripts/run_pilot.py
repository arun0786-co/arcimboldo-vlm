"""encoder pilot: zero-shot clip (b/32, b/16) and dinov2-small centroid probe on the stimulus set.

.venv/bin/python scripts/run_pilot.py --root data --device mps
writes per-item scores to outputs/pilot/records.jsonl (not committed) and the aggregated tables to
results/pilot_summary.json (committed). view modes: whole image downsampled to 32, 64, 128, 224, 448
(the processor then resizes to the model input), and tile2 (2x2 tiles of the 448 render, scores averaged).
a photo sanity set (the animal cutouts used as conflict parts, on white) is scored at 448.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from arcim import metrics as M
from arcim import probe as P
from arcim.coco import ANIMALS
from arcim.stimuli import SIZE

MODES = [32, 64, 128, 224, 448, "tile2"]


def photos(root):
    """animal cutouts centred on a white 448 canvas, longest side 0.8 * 448."""
    out = []
    for path in sorted((Path(root) / "assets" / "parts").glob("*.png")):
        cls = path.stem.rsplit("_", 1)[0]
        if cls not in ANIMALS:
            continue
        im = Image.open(path).convert("RGBA")
        s = 0.8 * SIZE / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
        bg = Image.new("RGBA", (SIZE, SIZE), (255, 255, 255, 255))
        bg.alpha_composite(im, ((SIZE - im.width) // 2, (SIZE - im.height) // 2))
        out.append({"id": f"photo_{path.stem}", "cls": cls, "sil": -1, "cond": "photo", "n": 0,
                    "part_kind": "", "part_label": "", "part_side_px": 0.0, "img": bg.convert("RGB")})
    return out


def flat(rows, mode):
    """all images for one mode and the index of the row each came from."""
    ims, idx = [], []
    for i, r in enumerate(rows):
        v = P.view(r["img"], mode)
        ims += v
        idx += [i] * len(v)
    return ims, np.asarray(idx)


def pool(x, idx, n):
    """mean over the views of each row."""
    out = np.zeros((n, x.shape[1]))
    np.add.at(out, idx, x)
    return out / np.bincount(idx, minlength=n)[:, None]


def run_clip(name, rows, photo, device):
    m = P.Clip(name, device=device)
    recs = []
    for mode in MODES:
        ims, idx = flat(rows, mode)
        s = pool(m.logits(ims), idx, len(rows))
        recs += [{**strip(r), "model": name, "r": mode, "scores": s[i].round(4).tolist()} for i, r in enumerate(rows)]
    s = m.logits([r["img"] for r in photo])
    recs += [{**strip(r), "model": name, "r": 448, "scores": s[i].round(4).tolist()} for i, r in enumerate(photo)]
    return recs


def run_dino(rows, photo, device):
    m = P.Dino(device=device)
    recs = []
    for mode in MODES:
        ims, idx = flat(rows, mode)
        f = pool(m.features(ims), idx, len(rows))
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        ref = [i for i, r in enumerate(rows) if r["cond"] == "solid"]
        s = P.centroid_scores(f, f[ref], [rows[i]["cls"] for i in ref], [rows[i]["sil"] for i in ref],
                              [r["cls"] for r in rows], [r["sil"] for r in rows])
        recs += [{**strip(r), "model": "dinov2-s", "r": mode, "scores": s[i].round(5).tolist()} for i, r in enumerate(rows)]
        if mode == 448:
            pf = m.features([r["img"] for r in photo])
            ps = P.centroid_scores(pf, f[ref], [rows[i]["cls"] for i in ref], [rows[i]["sil"] for i in ref],
                                   [r["cls"] for r in photo], [r["sil"] for r in photo])
            recs += [{**strip(r), "model": "dinov2-s", "r": 448, "scores": ps[i].round(5).tolist()}
                     for i, r in enumerate(photo)]
    return recs


def strip(r):
    return {k: v for k, v in r.items() if k in ("id", "cls", "sil", "cond", "n", "part_kind", "part_label", "part_side_px")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data")
    p.add_argument("--device", default="cpu")
    p.add_argument("--models", default="clip-b32,clip-b16,dinov2-s")
    p.add_argument("--out", default="outputs/pilot")
    p.add_argument("--summary", default="results/pilot_summary.json")
    p.add_argument("--limit", type=int, default=0, help="first n stimuli only (smoke test)")
    a = p.parse_args()
    t0 = time.time()
    root = Path(a.root)
    rows = [json.loads(l) for l in (root / "stimuli" / "manifest.jsonl").read_text().splitlines()]
    rows = rows[: a.limit or None]
    for r in rows:
        r["img"] = Image.open(root / "stimuli" / f"{r['id']}.png").convert("RGB")
    photo = photos(root)
    print(f"{len(rows)} stimuli, {len(photo)} photos, {time.time() - t0:.0f}s", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for name in a.models.split(","):
        recs = run_dino(rows, photo, a.device) if name == "dinov2-s" else run_clip(name, rows, photo, a.device)
        records += recs
        print(f"{name}: {len(recs)} records, {time.time() - t0:.0f}s", flush=True)
    with open(out / "records.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    summary = {"aggregate": M.aggregate(records, P.GEOMETRY), "configural": M.configural(records),
               "seconds": round(time.time() - t0), "device": a.device}
    Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(a.summary).write_text(json.dumps(summary, indent=1))
    print(f"done, {time.time() - t0:.0f}s -> {a.summary}")


if __name__ == "__main__":
    main()
