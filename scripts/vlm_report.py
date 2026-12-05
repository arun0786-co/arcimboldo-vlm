"""markdown tables and the H3 check for the qwen3-vl tiling run.

.venv/bin/python scripts/vlm_report.py outputs/vlm/full.jsonl --summary results/vlm_summary.json > results/vlm_tables.md
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arcim import vlm as V  # noqa: E402

VIEWS = ["native", "tile2", "crop"]
NS = {"solid": [0], "arranged": [4, 16, 64, 256], "scrambled": [4, 16, 64, 256], "conflict": [4, 16, 64, 256]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jsonl")
    p.add_argument("--summary")
    p.add_argument("--note", default="")
    a = p.parse_args()
    rows = [json.loads(l) for l in Path(a.jsonl).read_text().splitlines()]
    c = V.cells(rows)
    sils = len({(r["cls"], r["sil"]) for r in rows})
    toks = sorted({r["tokens"] for r in rows})
    print(f"pilot, qwen3-vl-2b-instruct, {len(rows) // len(VIEWS)} stimuli, {sils} silhouettes, "
          f"visual tokens per view {toks}. {a.note}\n")
    print("views: native = whole 448 render; tile2 = four quarter tiles as four images (no global view); "
          "crop = centre half. chance 0.10.\n")
    for key, title, conds in [("whole_acc", "whole accuracy", NS), ("part_rate", "part-animal report, conflict",
                                                                    {"conflict": NS["conflict"]})]:
        print(f"{title}\n")
        print("| cond | n | " + " | ".join(VIEWS) + " |\n|---|---|" + "---|" * len(VIEWS))
        for cond, ns in conds.items():
            for n in ns:
                vals = [c.get((v, cond, n), {}).get(key) for v in VIEWS]
                print(f"| {cond} | {n} | " + " | ".join("" if x is None else f"{x:.2f}" for x in vals) + " |")
        print()
    checks = {}
    print("H3: view minus native, whole accuracy, paired by stimulus, averaged over n within silhouette, 95% bootstrap over silhouettes (items = silhouettes)\n")
    print("| view | cond | n | items | diff | 95% ci |\n|---|---|---|---|---|---|")
    for view in ["tile2", "crop"]:
        for cond, ns in [("arranged", [16, 64]), ("arranged", [4, 16, 64, 256]), ("solid", [0]),
                         ("scrambled", [4, 16, 64, 256])]:
            d = V.view_diff(rows, view, cond, ns)
            checks[f"{view}|{cond}|{','.join(map(str, ns))}"] = d
            print(f"| {view} | {cond} | {','.join(map(str, ns))} | {d['items']} | {d['diff']:+.2f} | "
                  f"[{d['lo']:+.2f}, {d['hi']:+.2f}] |")
    print("\nexcess drop: (view - native) on arranged minus (view - native) on the solid silhouette, per "
          "silhouette, 95% bootstrap. negative = the view hurts the made-of-parts version beyond what it does "
          "to the plain outline\n")
    print("| view | n | items | excess | 95% ci |\n|---|---|---|---|---|")
    for view in ["tile2", "crop"]:
        for ns in [[16, 64], [4, 16, 64, 256]]:
            d = V.excess_drop(rows, view, ns)
            checks[f"excess|{view}|{','.join(map(str, ns))}"] = d
            print(f"| {view} | {','.join(map(str, ns))} | {d['items']} | {d['diff']:+.2f} | "
                  f"[{d['lo']:+.2f}, {d['hi']:+.2f}] |")
    print("\npart count and configural checks per view, paired over silhouettes, 95% bootstrap\n")
    print("| view | check | diff | 95% ci |\n|---|---|---|---|")
    for view in VIEWS:
        h1 = V.pair_diff(rows, view, ("arranged", 256), ("arranged", 4))
        cf = V.pair_diff(rows, view, ("arranged", 256), ("scrambled", 256))
        checks[f"h1|{view}"], checks[f"configural256|{view}"] = h1, cf
        print(f"| {view} | arranged n=256 - n=4 | {h1['diff']:+.2f} | [{h1['lo']:+.2f}, {h1['hi']:+.2f}] |")
        print(f"| {view} | arranged - scrambled, n=256 | {cf['diff']:+.2f} | [{cf['lo']:+.2f}, {cf['hi']:+.2f}] |")
    print("\npredicted label share per view (all stimuli)\n")
    shares = {v: V.pred_share(rows, v) for v in VIEWS}
    for v in VIEWS:
        print(f"- {v}: " + ", ".join(f"{k} {s:.2f}" for k, s in list(shares[v].items())[:4]))
    if a.summary:
        Path(a.summary).write_text(json.dumps({
            "model": "Qwen/Qwen3-VL-2B-Instruct", "stimuli": len(rows) // len(VIEWS), "silhouettes": sils,
            "tokens": toks, "cells": [{"view": k[0], "cond": k[1], "n": k[2], **v} for k, v in sorted(c.items())],
            "h3": checks, "pred_share": shares}, indent=1) + "\n")


if __name__ == "__main__":
    main()
