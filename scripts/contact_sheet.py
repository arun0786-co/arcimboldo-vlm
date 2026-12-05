"""small contact sheet of example stimuli for docs/.

.venv/bin/python scripts/contact_sheet.py --root data --out docs/contact_sheet.png
rows: a few silhouettes. columns: solid, arranged at each part count, scrambled 64, conflict 64, and the
arranged 64 image downsampled to 32 (shown enlarged with nearest neighbour).
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from arcim.stimuli import downsample

COLS = [("solid", 0), ("arranged", 4), ("arranged", 16), ("arranged", 64), ("arranged", 256),
        ("scrambled", 64), ("conflict", 64)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data")
    p.add_argument("--out", default="docs/contact_sheet.png")
    p.add_argument("--rows", default="cow_0,elephant_1,giraffe_0,cat_2")
    p.add_argument("--cell", type=int, default=112)
    a = p.parse_args()
    rows = a.rows.split(",")
    c, head = a.cell, 14
    sheet = Image.new("RGB", (c * (len(COLS) + 1), head + c * len(rows)), "white")
    d = ImageDraw.Draw(sheet)
    for j, (cond, n) in enumerate(COLS + [("arranged", 64)]):
        d.text((j * c + 3, 1), "arranged 64 @32px" if j == len(COLS) else f"{cond} {n}" if n else cond, fill="black")
    for i, stem in enumerate(rows):
        for j, (cond, n) in enumerate(COLS + [("arranged", 64)]):
            im = Image.open(Path(a.root) / "stimuli" / f"{stem}_{cond}_{n}.png").convert("RGB")
            if j == len(COLS):
                im = downsample(im, 32).resize((c, c), Image.NEAREST)
            sheet.paste(im.resize((c, c), Image.LANCZOS), (j * c, head + i * c))
    sheet.save(a.out, optimize=True)
    print(a.out, sheet.size)


if __name__ == "__main__":
    main()
