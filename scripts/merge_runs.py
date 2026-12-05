"""merge per-model pilot runs into one summary.

run_pilot.py is run once per model so each cpu job stays short; this joins their records.

.venv/bin/python scripts/merge_runs.py outputs/pilot/clip-b32 outputs/pilot/clip-b16 outputs/pilot/dinov2-s \
    --summary results/pilot_summary.json
"""
import argparse
import json
from pathlib import Path

from arcim import metrics as M
from arcim.probe import GEOMETRY


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="dirs with records.jsonl and summary.json")
    p.add_argument("--summary", default="results/pilot_summary.json")
    a = p.parse_args()
    records, seconds, devices = [], {}, set()
    for d in map(Path, a.runs):
        records += [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines()]
        s = json.loads((d / "summary.json").read_text())
        seconds[d.name] = s["seconds"]
        devices.add(s["device"])
    summary = {"aggregate": M.aggregate(records, GEOMETRY), "configural": M.configural(records),
               "h1": M.part_count_effect(records),
               "seconds": sum(seconds.values()), "seconds_per_run": seconds, "device": ",".join(sorted(devices))}
    Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(a.summary).write_text(json.dumps(summary, indent=1))
    print(f"{len(records)} records -> {a.summary}")


if __name__ == "__main__":
    main()
