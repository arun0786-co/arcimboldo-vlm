"""scoring for the vlm tiling run (scripts/vlm_tiling_stub.py output, one row per stimulus and view).

whole     the predicted animal (argmax of the 10 option letters) equals the silhouette class
part      conflict stimuli only: the predicted animal equals the part animal
view diff acc(view) - acc(native) on the same stimuli, paired by (cls, sil), with a bootstrap interval
the paired functions take f (default whole) so other 0/1 scores, e.g. open-ended whole words, reuse them.
"""
from collections import Counter, defaultdict

import numpy as np

from .metrics import bootstrap_mean


def whole(r):
    return int(r["pred"] == r["cls"])


def part(r):
    return int(r["pred"] == r["part_label"]) if r["cond"] == "conflict" else None


def cells(rows):
    """{(view, cond, n): {"items", "whole_acc", "part_rate"}}."""
    g = defaultdict(list)
    for r in rows:
        g[(r["view"], r["cond"], r["n"])].append(r)
    out = {}
    for k, rs in g.items():
        p = [part(r) for r in rs if part(r) is not None]
        out[k] = {"items": len(rs), "whole_acc": float(np.mean([whole(r) for r in rs])),
                  "part_rate": float(np.mean(p)) if p else None}
    return out


def view_diff(rows, view, cond, ns, base="native", f=whole):
    """acc(view) - acc(base), paired by stimulus, averaged over the given part counts within each silhouette,
    then bootstrapped over silhouettes. items = silhouettes."""
    d = {(r["cls"], r["sil"], r["n"], r["view"]): f(r) for r in rows if r["cond"] == cond and r["n"] in ns}
    per_sil = defaultdict(list)
    for k in d:
        if k[3] == view and k[:3] + (base,) in d:
            per_sil[k[:2]].append(d[k] - d[k[:3] + (base,)])
    diff = [float(np.mean(v)) for _, v in sorted(per_sil.items())]
    lo, hi = bootstrap_mean(diff)
    return {"items": len(diff), "diff": float(np.mean(diff)) if diff else float("nan"), "lo": lo, "hi": hi}


def pred_share(rows, view):
    """share of each predicted animal in one view (shows label collapse)."""
    c = Counter(r["pred"] for r in rows if r["view"] == view)
    n = sum(c.values())
    return {k: v / n for k, v in c.most_common()}


def excess_drop(rows, view, ns, base="native", f=whole):
    """per silhouette: [acc(view) - acc(base)] on arranged (mean over ns) minus the same on the solid
    silhouette, bootstrapped over silhouettes. negative = tiling hurts the made-of-parts version more than
    the plain outline, i.e. more than cutting the outline alone would explain."""
    d = {(r["cls"], r["sil"], r["cond"], r["n"], r["view"]): f(r) for r in rows}
    out = []
    for cls, sil in sorted({(r["cls"], r["sil"]) for r in rows}):
        s = [d.get((cls, sil, "solid", 0, v)) for v in (view, base)]
        a = [(d.get((cls, sil, "arranged", n, view)), d.get((cls, sil, "arranged", n, base))) for n in ns]
        a = [x - y for x, y in a if x is not None and y is not None]
        if None not in s and a:
            out.append(float(np.mean(a)) - (s[0] - s[1]))
    lo, hi = bootstrap_mean(out)
    return {"items": len(out), "diff": float(np.mean(out)) if out else float("nan"), "lo": lo, "hi": hi}


def pair_diff(rows, view, a, b, f=whole):
    """acc at (cond, n) = a minus acc at b in one view, paired over silhouettes, with a bootstrap interval."""
    d = {(r["cls"], r["sil"], r["cond"], r["n"]): f(r) for r in rows if r["view"] == view}
    units = sorted({k[:2] for k in d if k[:2] + a in d and k[:2] + b in d})
    diff = [d[u + a] - d[u + b] for u in units]
    lo, hi = bootstrap_mean(diff)
    return {"items": len(diff), "diff": float(np.mean(diff)) if diff else float("nan"), "lo": lo, "hi": hi}
