"""qwen3-vl-2b on the stimuli: native view vs fixed 2x2 tiles vs one centre crop (H3).

uses the GATM harness read-only by path (../GATM/src/gatm/vlm.py: render, score, LETTERS); nothing in
GATM is changed. forced choice over the 10 animals as option letters, scored by the letter logits, so the
answer set is shown to the model (see docs/plan.md for the open-ended follow-up).

  .venv/bin/python scripts/vlm_tiling_stub.py --out outputs/vlm/full.jsonl   # heavy: take the lock first
all 650 stimuli took 1971 s on mps (about 3 s per stimulus for the three views); --limit 20 took 59 s.
needs torch, transformers and the cached Qwen/Qwen3-VL-2B-Instruct weights.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "GATM" / "src"))  # read-only use of the GATM harness

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

from gatm.vlm import LETTERS, render, score  # noqa: E402

from arcim.coco import ANIMALS  # noqa: E402

PROMPT = ("What animal does this image show as a whole? Ignore what it is made of.\n"
          + "\n".join(f"({LETTERS[i]}) {a}" for i, a in enumerate(ANIMALS))
          + "\nAnswer with the option's letter from the given choices directly.")


def views(img, tokens, px):
    """(name, [(image, region)]) at a matched total token budget."""
    s = img.width
    native = [(0, 0, s, s)]
    tiles = [(x, y, x + s / 2, y + s / 2) for y in (0, s / 2) for x in (0, s / 2)]
    crop = [(s / 4, s / 4, 3 * s / 4, 3 * s / 4)]
    return {"native": [(r, tokens) for r in native], "tile2": [(r, tokens // 4) for r in tiles],
            "crop": [(r, tokens) for r in crop]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    p.add_argument("--px", type=int, default=32)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--device", default="mps")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--sils", default="", help="comma list of silhouette indices to keep, e.g. 0")
    p.add_argument("--conds", default="", help="comma list of conditions to keep, e.g. solid,arranged")
    p.add_argument("--out", default=str(ROOT / "outputs" / "vlm" / "tiling.jsonl"))
    a = p.parse_args()
    rows = [json.loads(l) for l in (ROOT / "data" / "stimuli" / "manifest.jsonl").read_text().splitlines()]
    if a.sils:
        rows = [r for r in rows if r["sil"] in {int(x) for x in a.sils.split(",")}]
    if a.conds:
        rows = [r for r in rows if r["cond"] in set(a.conds.split(","))]
    rows = rows[: a.limit or None]
    processor = AutoProcessor.from_pretrained(a.model)
    processor.image_processor.size = {"shortest_edge": a.px**2, "longest_edge": 16384 * a.px**2}
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out.open("a") as f:
        for r in rows:
            img = Image.open(ROOT / "data" / "stimuli" / f"{r['id']}.png").convert("RGB")
            for name, parts in views(img, a.tokens, a.px).items():
                ims = [render(img, reg, t, a.px) for reg, t in parts]
                logp, used = score(model, processor, ims, PROMPT, len(ANIMALS))
                f.write(json.dumps({**r, "view": name, "tokens": used, "logp": logp.tolist(),
                                    "pred": ANIMALS[int(logp.argmax())]}) + "\n")
            print(f"{r['id']} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
