"""qwen-vl family on the stimuli: views x token budgets, forced choice and open-ended (Ada, cuda, fp16).

one row per stimulus, view and budget. choice rows: log probs of the 10 option letters (A-J) as the first
answer token, as in scripts/vlm_tiling_stub.py. open rows: a greedy answer to a neutral question, scored
later by arcim.openended. views are defined in arcim.views; nothing here needs the GATM checkout.

  python scripts/vlm_run.py --budgets 64,256,1024 --shard 0/4 --out outputs/vlm2/qwen3/choice_0.jsonl

the job scripts in jobs/ run this on Ada. fp16 is used because Turing has no bf16; every row records whether
the logits were finite.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

from arcim import views as W  # noqa: E402
from arcim.coco import ANIMALS  # noqa: E402

LETTERS = "ABCDEFGHIJK"
CHOICE_PROMPT = ("What animal does this image show as a whole? Ignore what it is made of.\n"
                 + "\n".join(f"({LETTERS[i]}) {a}" for i, a in enumerate(ANIMALS))
                 + "\nAnswer with the option's letter from the given choices directly.")
OPEN_PROMPT = "What is in this image? Answer in a few words."
PX = {"Qwen/Qwen3-VL-2B-Instruct": 32, "Qwen/Qwen2.5-VL-3B-Instruct": 28}


def inputs_for(processor, images, prompt, device):
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]
    x = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                      add_generation_prompt=True, return_dict=True, return_tensors="pt")
    return x.to(device)


def visual_tokens(x, merge=2):
    return int(x["image_grid_thw"].prod(-1).sum()) // merge**2


@torch.no_grad()
def choice(model, processor, images):
    x = inputs_for(processor, images, CHOICE_PROMPT, model.device)
    logits = model(**x).logits[0, -1].float()
    finite = bool(torch.isfinite(logits).all())
    ids = [processor.tokenizer.convert_tokens_to_ids(c) for c in LETTERS[:len(ANIMALS)]]
    return torch.log_softmax(logits, -1)[ids].cpu(), visual_tokens(x), finite


@torch.no_grad()
def answer(model, processor, images, max_new_tokens):
    x = inputs_for(processor, images, OPEN_PROMPT, model.device)
    out = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False, output_scores=True,
                         return_dict_in_generate=True)
    finite = all(bool(torch.isfinite(s).all()) for s in out.scores)
    text = processor.batch_decode(out.sequences[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return text.strip(), visual_tokens(x), finite


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    p.add_argument("--px", type=int, default=0, help="pixel unit (patch x merge); default from the model name")
    p.add_argument("--mode", default="choice", choices=["choice", "open"])
    p.add_argument("--budgets", default="256")
    p.add_argument("--views", default=",".join(W.VIEWS))
    p.add_argument("--views-at", default="", help="budget:view,view;... overrides --views per budget")
    p.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--shard", default="0/1", help="i/k: keep silhouettes with (class index * 100 + sil) % k == i")
    p.add_argument("--conds", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=20)
    p.add_argument("--stimuli", default=str(ROOT / "data" / "stimuli"))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    px = a.px or PX[a.model]
    budgets = [int(b) for b in a.budgets.split(",")]
    plan = {b: a.views.split(",") for b in budgets}
    for item in filter(None, a.views_at.split(";")):
        b, vs = item.split(":")
        plan[int(b)] = vs.split(",")
    i, k = map(int, a.shard.split("/"))
    rows = [json.loads(l) for l in (Path(a.stimuli) / "manifest.jsonl").read_text().splitlines()]
    rows = [r for r in rows if (ANIMALS.index(r["cls"]) * 100 + r["sil"]) % k == i]
    if a.conds:
        rows = [r for r in rows if r["cond"] in set(a.conds.split(","))]
    rows = rows[: a.limit or None]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():  # resume after a requeue or timeout
        for l in out.read_text().splitlines():
            d = json.loads(l)
            done.add((d["id"], d["view"], d["budget"]))
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(a.model)
    processor.image_processor.size = {"shortest_edge": px**2, "longest_edge": 16384 * px**2}
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[a.dtype]
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=dtype).to(a.device).eval()
    print(f"model {a.model} {a.dtype} px {px} loaded in {time.time() - t0:.0f}s; {len(rows)} stimuli, "
          f"plan {plan}, {len(done)} rows already done", flush=True)
    t0 = time.time()
    n_bad = 0
    with out.open("a") as f:
        for j, r in enumerate(rows):
            img = Image.open(Path(a.stimuli) / f"{r['id']}.png").convert("RGB")
            for b, vs in plan.items():
                for v in vs:
                    if (r["id"], v, b) in done:
                        continue
                    ims = W.images(img, v, b, px)
                    rec = {**r, "model": a.model, "dtype": a.dtype, "mode": a.mode, "view": v, "budget": b,
                           "expected_tokens": W.expected_tokens(v, img.width, b, px)}
                    if a.mode == "choice":
                        logp, used, finite = choice(model, processor, ims)
                        rec.update(tokens=used, finite=finite, logp=logp.tolist(),
                                   pred=ANIMALS[int(logp.argmax())])
                    else:
                        text, used, finite = answer(model, processor, ims, a.max_new_tokens)
                        rec.update(tokens=used, finite=finite, text=text)
                    n_bad += not rec["finite"]
                    f.write(json.dumps(rec) + "\n")
            f.flush()
            if j % 20 == 0 or j == len(rows) - 1:
                print(f"{j + 1}/{len(rows)} {r['id']} {time.time() - t0:.0f}s nonfinite {n_bad}", flush=True)
    print(f"done {len(rows)} stimuli in {time.time() - t0:.0f}s, nonfinite rows {n_bad}", flush=True)


if __name__ == "__main__":
    main()
