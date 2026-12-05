"""scoring and aggregation.

whole      10-way animal argmax equals the silhouette class
part       the label of the parts wins: for food parts, the 15-way (animals + foods) argmax equals the
           food; for conflict parts, the 10-way argmax equals the part animal. needs text, so clip only
configural acc(arranged) - acc(scrambled) at the same model, resolution and part count, paired by
           silhouette
part size  nominal part side sqrt(silhouette area / n) in the 448 canvas, expressed (a) in encoder
           patches at the model input and (b) in pixels of the downsampled image (how much detail
           survives)
"""
from collections import defaultdict

import numpy as np

from .coco import ANIMALS, FOODS

LABELS = ANIMALS + FOODS


def score(rec):
    s = np.asarray(rec["scores"])
    whole = int(np.argmax(s[:len(ANIMALS)]) == ANIMALS.index(rec["cls"]))
    part = None
    if rec["part_label"] and len(s) == len(LABELS):
        if rec["part_kind"] == "food":
            part = int(LABELS[int(np.argmax(s))] == rec["part_label"])
        else:
            part = int(ANIMALS[int(np.argmax(s[:len(ANIMALS)]))] == rec["part_label"])
    return whole, part


def part_size_patches(side_px, resize, patch, canvas=448):
    return side_px * resize / canvas / patch


def part_size_pixels(side_px, r, canvas=448):
    return side_px * r / canvas


def sizes(side_px, mode, g, canvas=448):
    """(geometric, effective) part side in encoder patches for a view mode.
    geometric: how many patches a part spans at the model input.
    effective: the same, but counting only the pixels that carry detail, so an image downsampled below
    the model input (and upsampled again by the processor) gets a smaller value.
    tile2 cuts the canvas into 2x2 tiles and resizes each to the model input, so parts are twice as big."""
    if mode == "tile2":
        v = side_px * 2 * g["resize"] / canvas / g["patch"]
        return v, v
    return (side_px * g["resize"] / canvas / g["patch"],
            side_px * min(mode, g["resize"]) / canvas / g["patch"])


def bootstrap_mean(units, reps=2000, seed=0):
    """percentile 95% interval of the mean over units (one value per silhouette)."""
    u = np.asarray(units, float)
    if len(u) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = u[rng.integers(0, len(u), (reps, len(u)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def aggregate(records, geometry):
    """one row per (model, r, cond, n)."""
    groups = defaultdict(list)
    for rec in records:
        groups[(rec["model"], rec["r"], rec["cond"], rec["n"])].append(rec)
    rows = []
    for (model, r, cond, n), recs in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        w, p = zip(*(score(x) for x in recs))
        lo, hi = bootstrap_mean(w)
        side = float(np.mean([x["part_side_px"] for x in recs]))
        geo, eff = sizes(side, r, geometry[model]) if n else (None, None)
        parts = [v for v in p if v is not None]
        rows.append({"model": model, "r": r, "cond": cond, "n": n, "items": len(recs),
                     "whole_acc": float(np.mean(w)), "whole_lo": lo, "whole_hi": hi,
                     "part_rate": float(np.mean(parts)) if parts else None,
                     "part_side_px448": side,
                     "part_patches": geo, "part_patches_eff": eff})
    return rows


def configural(records):
    """acc(arranged) - acc(scrambled) per (model, r, n), paired by (cls, sil), with a bootstrap interval."""
    by = defaultdict(dict)
    for rec in records:
        if rec["cond"] in ("arranged", "scrambled"):
            by[(rec["model"], rec["r"], rec["n"])][(rec["cls"], rec["sil"], rec["cond"])] = score(rec)[0]
    rows = []
    for (model, r, n), d in sorted(by.items(), key=lambda kv: tuple(map(str, kv[0]))):
        units = sorted({k[:2] for k in d})
        diff = [d[u + ("arranged",)] - d[u + ("scrambled",)] for u in units
                if u + ("arranged",) in d and u + ("scrambled",) in d]
        lo, hi = bootstrap_mean(diff)
        rows.append({"model": model, "r": r, "n": n, "items": len(diff), "configural": float(np.mean(diff)),
                     "lo": lo, "hi": hi})
    return rows


def part_count_effect(records, r=224, cond="arranged", hi=256, lo=4):
    """H1: whole acc at n=hi minus n=lo per model at one view, paired by (cls, sil), with a bootstrap
    interval over silhouettes. part-report rates at both counts are given when the model has text."""
    by = defaultdict(dict)
    for rec in records:
        if rec["cond"] == cond and rec["r"] == r and rec["n"] in (hi, lo):
            by[rec["model"]][(rec["cls"], rec["sil"], rec["n"])] = score(rec)
    rows = []
    for model, d in sorted(by.items()):
        units = sorted({k[:2] for k in d if _paired(d, k[:2], hi, lo)})
        diff = [d[u + (hi,)][0] - d[u + (lo,)][0] for u in units]
        lo_ci, hi_ci = bootstrap_mean(diff)
        parts = {n: [d[u + (n,)][1] for u in units if d[u + (n,)][1] is not None] for n in (lo, hi)}
        rows.append({"model": model, "r": r, "items": len(diff), "diff": float(np.mean(diff)),
                     "lo": lo_ci, "hi": hi_ci,
                     **{f"part_rate_n{n}": (float(np.mean(v)) if v else None) for n, v in parts.items()}})
    return rows


def _paired(d, u, hi, lo):
    return u + (hi,) in d and u + (lo,) in d
