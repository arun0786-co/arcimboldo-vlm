"""tables and checks for the second vlm round (scripts/vlm_run.py output, run on ada).

  python scripts/vlm_round2_report.py outputs/vlm2/qwen3/*.jsonl --summary results/vlm2_qwen3_summary.json \
      --mac outputs/vlm/full.jsonl > results/vlm2_qwen3_tables.md

views are keyed "view@budget". primary strong-H3 test (docs/plan.md, 2026-12-06): excess of
(tile2g - thumb) over the solid change at T = 256, arranged n = 16, 64.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arcim import openended as O  # noqa: E402
from arcim import vlm as V  # noqa: E402

NS = {"solid": [0], "arranged": [4, 16, 64, 256], "scrambled": [4, 16, 64, 256], "conflict": [4, 16, 64, 256]}
ORDER = ["native", "tile2", "tileov", "thumb", "tile2g", "crop"]
MID = [16, 64]
ALL = [4, 16, 64, 256]


def fmt(d):
    return f"{d['diff']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]" if d["items"] else "n/a"


def load(paths):
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
    seen, out = set(), []
    for r in rows:  # a resumed shard can repeat a row; keep the first
        k = (r["id"], r["view"], r["budget"], r["mode"])
        if k not in seen:
            seen.add(k)
            out.append({**r, "vb": r["view"], "view": f"{r['view']}@{r['budget']}"})
    return out


def keys_present(rows, budget):
    have = {r["vb"] for r in rows if r["budget"] == budget}
    return [f"{v}@{budget}" for v in ORDER if v in have]


def acc_table(rows, cols, f, conds=NS, rate=False):
    g = defaultdict(list)
    for r in rows:
        v = f(r)
        if v is not None:
            g[(r["view"], r["cond"], r["n"])].append(v)
    lines = ["| cond | n | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for cond, ns in conds.items():
        for n in ns:
            vals = [g.get((c, cond, n)) for c in cols]
            if not any(vals):
                continue
            lines.append(f"| {cond} | {n} | " + " | ".join("" if not v else f"{np.mean(v):.2f}" for v in vals) + " |")
    return "\n".join(lines)


def subset(rows, which):
    return [r for r in rows if (r["sil"] < 5) == (which == "old")]


def choice_report(rows, summary, mac_rows):
    budgets = sorted({r["budget"] for r in rows})
    sils = len({(r["cls"], r["sil"]) for r in rows})
    bad = sum(not r["finite"] for r in rows)
    mism = Counter((r["view"], r["tokens"], r["expected_tokens"]) for r in rows if r["tokens"] != r["expected_tokens"])
    toks = {r["view"]: r["tokens"] for r in rows}
    print(f"## forced choice\n\n{len(rows)} rows, {sils} silhouettes, {len({r['id'] for r in rows})} stimuli, "
          f"nonfinite logits in {bad} rows, token count mismatches {dict(mism) or 0}.\n")
    print("visual tokens per view: " + ", ".join(f"{k} {v}" for k, v in sorted(toks.items())) + "\n")
    summary["choice"] = {"rows": len(rows), "silhouettes": sils, "nonfinite": bad, "tokens": toks}
    cells = {}
    for b in budgets:
        cols = keys_present(rows, b)
        print(f"### whole accuracy, T = {b} (chance 0.10)\n\n{acc_table(rows, cols, V.whole)}\n")
        for k, c in V.cells([r for r in rows if r["budget"] == b]).items():
            cells["|".join(map(str, k))] = c
    summary["choice"]["cells"] = cells
    if any(r["cond"] == "conflict" for r in rows):
        print("### part-animal report on conflict stimuli\n")
        cols = [c for b in budgets for c in keys_present(rows, b)]
        print(acc_table(rows, cols, V.part, {"conflict": ALL}) + "\n")

    print("### H3: view minus base, paired over silhouettes (items), 95% bootstrap\n")
    print("excess = (view - base) on arranged minus (view - base) on the solid silhouette, per silhouette.\n")
    print("| T | view | base | arranged n=16,64 | solid | excess n=16,64 | excess all n |\n|---|---|---|---|---|---|---|")
    checks = {}
    for b in budgets:
        have = keys_present(rows, b)
        pairs = [(f"{v}@{b}", f"native@{b}") for v in ["tile2", "tileov", "tile2g", "crop", "thumb"]]
        pairs += [(f"tile2g@{b}", f"thumb@{b}"), (f"tile2@{b}", f"thumb@{b}")]
        for view, base in pairs:
            if view not in have or base not in have:
                continue
            ar = V.view_diff(rows, view, "arranged", MID, base)
            so = V.view_diff(rows, view, "solid", [0], base)
            ex = V.excess_drop(rows, view, MID, base)
            ea = V.excess_drop(rows, view, ALL, base)
            checks[f"{view}-{base}"] = {"arranged_16_64": ar, "solid": so, "excess_16_64": ex, "excess_all": ea}
            print(f"| {b} | {view.split('@')[0]} | {base.split('@')[0]} | {fmt(ar)} | {fmt(so)} | {fmt(ex)} | {fmt(ea)} |")
    print()
    if "tile2g@256" in {r["view"] for r in rows}:
        print("primary test (tile2g - thumb, T = 256, excess n = 16, 64) by silhouette set:\n")
        for which in ["old", "new"]:
            s = subset(rows, which)
            if s:
                d = V.excess_drop(s, "tile2g@256", MID, "thumb@256")
                checks[f"primary_{which}"] = d
                print(f"- {which} silhouettes ({d['items']}): {fmt(d)}")
        print()
    summary["choice"]["h3"] = checks

    print("### token budget (native), whole accuracy\n")
    nat = [f"native@{b}" for b in budgets if f"native@{b}" in {r["view"] for r in rows}]
    print(acc_table(rows, nat, V.whole, {"solid": [0], "arranged": ALL, "scrambled": [256]}) + "\n")
    tb = {}
    if len(nat) > 1:
        print("| view | T high - T low | arranged n=16,64 | solid | excess n=16,64 |\n|---|---|---|---|---|")
        for v in ["native", "tile2", "tile2g", "thumb"]:
            for hi, lo in dict.fromkeys([(budgets[-1], budgets[0]), (budgets[-1], 256), (256, budgets[0])]):
                a, c = f"{v}@{hi}", f"{v}@{lo}"
                if hi == lo or a not in {r["view"] for r in rows} or c not in {r["view"] for r in rows}:
                    continue
                d = {"arranged": V.view_diff(rows, a, "arranged", MID, c), "solid": V.view_diff(rows, a, "solid", [0], c),
                     "excess": V.excess_drop(rows, a, MID, c)}
                tb[f"{a}-{c}"] = d
                print(f"| {v} | {hi} - {lo} | {fmt(d['arranged'])} | {fmt(d['solid'])} | {fmt(d['excess'])} |")
        print()
    if len(nat) > 1 and any(r["cond"] == "conflict" for r in rows):
        print("conflict stimuli (another animal's cutouts as parts), native, paired over silhouettes:\n")
        print("| T high - T low | n | whole | part animal |\n|---|---|---|---|")
        for hi, lo in dict.fromkeys([(budgets[-1], budgets[0]), (256, budgets[0]), (budgets[-1], 256)]):
            a, c = f"native@{hi}", f"native@{lo}"
            if hi == lo or a not in nat or c not in nat:
                continue
            for ns in (MID, [256]):
                w = V.view_diff(rows, a, "conflict", ns, c)
                pa = V.view_diff(rows, a, "conflict", ns, c, f=V.part)
                tb[f"conflict|{a}-{c}|{','.join(map(str, ns))}"] = {"whole": w, "part": pa}
                print(f"| {hi} - {lo} | {','.join(map(str, ns))} | {fmt(w)} | {fmt(pa)} |")
        print()
    if len(nat) > 3:  # fine sweeps: each budget against the next one, native only
        print("adjacent budgets, native:\n")
        print("| T high - T low | arranged n=16,64 | solid | excess n=16,64 |\n|---|---|---|---|")
        for lo, hi in zip(budgets, budgets[1:]):
            a, c = f"native@{hi}", f"native@{lo}"
            d = {"arranged": V.view_diff(rows, a, "arranged", MID, c), "solid": V.view_diff(rows, a, "solid", [0], c),
                 "excess": V.excess_drop(rows, a, MID, c)}
            tb[f"adjacent|{a}-{c}"] = d
            print(f"| {hi} - {lo} | {fmt(d['arranged'])} | {fmt(d['solid'])} | {fmt(d['excess'])} |")
        print()
    summary["choice"]["budget"] = tb

    print("### part count and configural checks, T = 256\n")
    print("| view | arranged n=256 - n=4 | arranged - scrambled, n=256 |\n|---|---|---|")
    h1 = {}
    for v in keys_present(rows, 256):
        a = V.pair_diff(rows, v, ("arranged", 256), ("arranged", 4))
        c = V.pair_diff(rows, v, ("arranged", 256), ("scrambled", 256))
        h1[v] = {"h1": a, "configural256": c}
        print(f"| {v} | {fmt(a)} | {fmt(c)} |")
    summary["choice"]["h1"] = h1
    print("\n### predicted label share (all stimuli, top 3)\n")
    shares = {v: V.pred_share(rows, v) for b in budgets for v in keys_present(rows, b)}
    for v, s in shares.items():
        print(f"- {v}: " + ", ".join(f"{k} {x:.2f}" for k, x in list(s.items())[:3]))
    summary["choice"]["pred_share"] = shares
    print()

    if mac_rows:
        m = {(r["id"], r["view"]): r for r in mac_rows}
        agree, accs = Counter(), defaultdict(list)
        for r in rows:
            if r["budget"] != 256 or r["vb"] not in ("native", "tile2", "crop"):
                continue
            o = m.get((r["id"], r["vb"]))
            if o:
                agree[r["vb"]] += o["pred"] == r["pred"]
                accs[r["vb"]].append((V.whole(o), V.whole(r)))
        print("### check against the first run (mac, mps, bf16), same 650 stimuli and views at T = 256\n")
        print("| view | stimuli | same answer | whole acc mac | whole acc ada |\n|---|---|---|---|---|")
        for v in ("native", "tile2", "crop"):
            if accs[v]:
                a = np.array(accs[v])
                print(f"| {v} | {len(a)} | {agree[v] / len(a):.2f} | {a[:, 0].mean():.2f} | {a[:, 1].mean():.2f} |")
        print()


def open_report(rows, summary):
    for r in rows:
        r.update({f"o_{k}": v for k, v in O.classify(r["text"], r["cls"], r["cond"], r["part_label"]).items()})
    bad = sum(not r["finite"] for r in rows)
    print(f"## open-ended\n\nprompt: \"What is in this image? Answer in a few words.\", greedy, 20 new tokens. "
          f"{len(rows)} rows, nonfinite scores in {bad} rows. scoring: src/arcim/openended.py.\n")
    budgets = sorted({r["budget"] for r in rows})
    cols = [c for b in budgets for c in keys_present(rows, b)]
    out = {"rows": len(rows), "nonfinite": bad}
    for key, title in [("o_whole", "names the silhouette class"), ("o_part", "names the parts (food or part animal)"),
                       ("o_other", "names another animal"), ("o_animal", "any animal word")]:
        print(f"### {title}\n\n{acc_table(rows, cols, lambda r, k=key: r[k])}\n")
    fw = lambda r: r["o_whole"]  # noqa: E731
    print("### open-ended whole-word rate: view minus base, 95% bootstrap over silhouettes\n")
    print("| view | base | arranged n=16,64 | solid | excess n=16,64 |\n|---|---|---|---|---|")
    checks = {}
    have = {r["view"] for r in rows}
    for b in budgets:
        for view, base in [(f"tile2@{b}", f"native@{b}"), (f"tile2g@{b}", f"native@{b}"), (f"tile2g@{b}", f"thumb@{b}"),
                           (f"thumb@{b}", f"native@{b}")]:
            if view in have and base in have:
                d = {"arranged": V.view_diff(rows, view, "arranged", MID, base, f=fw),
                     "solid": V.view_diff(rows, view, "solid", [0], base, f=fw),
                     "excess": V.excess_drop(rows, view, MID, base, f=fw)}
                checks[f"{view}-{base}"] = d
                print(f"| {view} | {base} | {fmt(d['arranged'])} | {fmt(d['solid'])} | {fmt(d['excess'])} |")
    fp = lambda r: r["o_part"]  # noqa: E731
    print("\npart-word rate on arranged, view minus native, n = 16, 64:\n")
    for b in budgets:
        for v in ["tile2", "tile2g", "thumb"]:
            if f"{v}@{b}" in have and f"native@{b}" in have:
                d = V.view_diff(rows, f"{v}@{b}", "arranged", MID, f"native@{b}", f=fp)
                checks[f"part|{v}@{b}-native@{b}"] = d
                print(f"- {v}@{b}: {fmt(d)}")
    out["checks"] = checks
    print("\n### most common answers per view (arranged, n = 64)\n")
    common = {}
    for c in cols:
        cnt = Counter(r["text"].lower().rstrip(".") for r in rows if r["view"] == c and r["cond"] == "arranged" and r["n"] == 64)
        common[c] = cnt.most_common(5)
        print(f"- {c}: " + "; ".join(f"\"{t}\" {k}" for t, k in cnt.most_common(5)))
    out["common_arranged_64"] = common
    summary["open"] = out
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jsonl", nargs="+")
    p.add_argument("--summary")
    p.add_argument("--mac", default="", help="first-run jsonl (mac, bf16) to compare against")
    p.add_argument("--note", default="")
    a = p.parse_args()
    rows = load(a.jsonl)
    models = sorted({r["model"] for r in rows})
    print(f"# second vlm round: {', '.join(models)} (pilot)\n\n{a.note}\n")
    summary = {"models": models}
    ch = [r for r in rows if r["mode"] == "choice"]
    op = [r for r in rows if r["mode"] == "open"]
    mac = [json.loads(l) for l in Path(a.mac).read_text().splitlines()] if a.mac and Path(a.mac).exists() else []
    if ch:
        choice_report(ch, summary, mac)
    if op:
        open_report(op, summary)
    if a.summary:
        Path(a.summary).write_text(json.dumps(summary, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
