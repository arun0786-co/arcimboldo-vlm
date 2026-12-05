"""markdown tables and H1-H3 checks from results/pilot_summary.json.

.venv/bin/python scripts/report.py results/pilot_summary.json > results/pilot_tables.md
"""
import json
import sys
from collections import defaultdict

import numpy as np

MODES = [32, 64, 128, 224, 448, "tile2"]
NS = [4, 16, 64, 256]


def table(agg, model, cond, key="whole_acc"):
    d = {(r["r"], r["n"]): r for r in agg if r["model"] == model and r["cond"] == cond}
    ns = NS if cond != "solid" else [0]
    lines = ["| n \\ view | " + " | ".join(map(str, MODES)) + " |", "|---" * (len(MODES) + 1) + "|"]
    for n in ns:
        cells = []
        for m in MODES:
            v = d.get((m, n), {}).get(key)
            cells.append("" if v is None else f"{v:.2f}")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def grouped_r2(y, groups):
    """share of variance in y explained by group means."""
    y = np.asarray(y, float)
    if y.var() == 0:
        return float("nan")
    by = defaultdict(list)
    for v, g in zip(y, groups):
        by[g].append(v)
    fit = np.array([np.mean(by[g]) for g in groups])
    return float(1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main():
    s = json.load(open(sys.argv[1]))
    agg, conf = s["aggregate"], s["configural"]
    models = sorted({r["model"] for r in agg})
    print(f"pilot, device {s['device']}, {s['seconds']} s total\n")
    for m in models:
        print(f"## {m}\n")
        photo = [r for r in agg if r["model"] == m and r["cond"] == "photo"]
        if photo:
            print(f"photo sanity (animal cutouts on white, 448): whole acc {photo[0]['whole_acc']:.2f} "
                  f"over {photo[0]['items']} items\n")
        for cond in ("solid", "arranged", "scrambled", "conflict"):
            print(f"whole accuracy, {cond} (chance 0.10)\n\n{table(agg, m, cond)}\n")
        if any(r["part_rate"] is not None for r in agg if r["model"] == m and r["cond"] == "arranged"):
            for cond in ("arranged", "scrambled", "conflict"):
                print(f"part-report rate, {cond}\n\n{table(agg, m, cond, 'part_rate')}\n")
        d = {(r["r"], r["n"]): r for r in conf if r["model"] == m}
        lines = ["| n \\ view | " + " | ".join(map(str, MODES)) + " |", "|---" * (len(MODES) + 1) + "|"]
        for n in NS:
            lines.append(f"| {n} | " + " | ".join(
                f"{d[(x, n)]['configural']:+.2f} [{d[(x, n)]['lo']:+.2f}, {d[(x, n)]['hi']:+.2f}]"
                if (x, n) in d else "" for x in MODES) + " |")
        print("configural index acc(arranged) - acc(scrambled), 95% bootstrap over silhouettes\n\n"
              + "\n".join(lines) + "\n")
        arr = [r for r in agg if r["model"] == m and r["cond"] == "arranged" and r["r"] != "tile2"]
        y = [r["whole_acc"] for r in arr]
        eff_bin = [round(np.log2(r["part_patches_eff"]) * 2) / 2 for r in arr]  # half-octave bins
        print(f"H2 check (arranged, 5 resolutions x 4 part counts = {len(arr)} cells): variance explained by "
              f"effective part size in patches (half-octave bins, {len(set(eff_bin))} bins) "
              f"{grouped_r2(y, eff_bin):.2f}; by part count alone {grouped_r2(y, [r['n'] for r in arr]):.2f}; "
              f"by resolution alone {grouped_r2(y, [r['r'] for r in arr]):.2f}\n")
        for h in s.get("h1", []):
            if h["model"] == m:
                pr = "" if h["part_rate_n4"] is None else (
                    f"; part-report rate n=4 {h['part_rate_n4']:.2f} -> n=256 {h['part_rate_n256']:.2f}")
                print(f"H1 check (arranged, 224 view, paired over {h['items']} silhouettes): whole acc n=256 minus "
                      f"n=4 {h['diff']:+.2f} [{h['lo']:+.2f}, {h['hi']:+.2f}]{pr}\n")
        t = {(r["r"], r["n"]): r["whole_acc"] for r in agg if r["model"] == m and r["cond"] == "arranged"}
        print("H3 encoder proxy, whole acc tile2 minus native 448: "
              + ", ".join(f"n={n} {t[('tile2', n)] - t[(448, n)]:+.2f}" for n in NS if ("tile2", n) in t) + "\n")
        print("part size in patches (geometric, at 448 view): "
              + ", ".join(f"n={r['n']} {r['part_patches']:.2f}" for r in arr if r["r"] == 448) + "\n")


if __name__ == "__main__":
    main()
