"""fetch coco assets (annotations by range request, ~130 single images) and render the stimulus set.

.venv/bin/python scripts/build_stimuli.py --root data
"""
import argparse
import time

from arcim import build


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data")
    p.add_argument("--n-sil", type=int, default=5)
    p.add_argument("--n-extra-sil", type=int, default=0, help="more silhouettes per class after the first n-sil")
    p.add_argument("--skip-fetch", action="store_true")
    a = p.parse_args()
    t = time.time()
    if not a.skip_fetch:
        idx = build.fetch_assets(a.root, n_sil=a.n_sil, n_extra_sil=a.n_extra_sil)
        print(f"assets: {len(idx)} instances from {len({r['image_id'] for r in idx})} images, {time.time() - t:.0f}s")
    rows = build.plan(n_sil=a.n_sil + a.n_extra_sil)
    path = build.build_stimuli(a.root, rows)
    print(f"stimuli: {len(rows)} -> {path}, {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
