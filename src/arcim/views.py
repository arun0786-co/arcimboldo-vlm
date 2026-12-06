"""views of a square stimulus at a fixed visual token budget, for the vlm runs.

grid_shape and render are copied from ../GATM/src/gatm/vlm.py (GATM commit 77cede6) so the Ada jobs do not
need the GATM checkout; the behaviour is the same. a view is a list of (region, tokens) pairs; each region
(x0, y0, x1, y1) of the 448 render is resized to a multiple of the model's pixel unit px (patch x merge)
with at most `tokens` visual tokens, and the images of a view go to the model together.

views at budget T (the 2x2 quarters are the tiles of the first run)
  native   the whole image at T
  tile2    the four quarters at T/4 each, no global view (the first run's tiling)
  tileov   four overlapping tiles, each 3/4 of the side, offsets 0 and 1/4, at T/4 each
  thumb    the whole image at T/5 (the global thumbnail alone)
  tile2g   the thumbnail (first) plus the four quarters, T/5 each: tiling that keeps the outline
  crop     the centre half at T
"""
import math

from PIL import Image

VIEWS = ("native", "tile2", "tileov", "thumb", "tile2g", "crop")


def grid_shape(width, height, tokens, px):
    """(w, h) in units of px with w * h <= tokens and the aspect ratio of width x height."""
    s = math.sqrt(tokens / (width * height)) * px
    w, h = max(1, math.floor(width * s / px)), max(1, math.floor(height * s / px))
    while w * h > tokens:
        if w >= h:
            w -= 1
        else:
            h -= 1
    return w, h


def render(img, region, tokens, px):
    """the region of img resized to a multiple of px with at most `tokens` visual tokens."""
    x0, y0, x1, y1 = region
    w, h = grid_shape(x1 - x0, y1 - y0, tokens, px)
    return img.crop((round(x0), round(y0), round(x1), round(y1))).resize((w * px, h * px), Image.BICUBIC)


def regions(name, s, budget):
    """[(region, tokens)] for one named view of an s x s image at a total budget."""
    full = (0, 0, s, s)
    quarters = [(x, y, x + s / 2, y + s / 2) for y in (0, s / 2) for x in (0, s / 2)]
    side = 3 * s / 4
    overlap = [(x, y, x + side, y + side) for y in (0, s / 4) for x in (0, s / 4)]
    if name == "native":
        return [(full, budget)]
    if name == "tile2":
        return [(r, budget // 4) for r in quarters]
    if name == "tileov":
        return [(r, budget // 4) for r in overlap]
    if name == "thumb":
        return [(full, budget // 5)]
    if name == "tile2g":
        return [(r, budget // 5) for r in [full] + quarters]
    if name == "crop":
        return [((s / 4, s / 4, 3 * s / 4, 3 * s / 4), budget)]
    raise ValueError(name)


def images(img, name, budget, px):
    return [render(img, reg, t, px) for reg, t in regions(name, img.width, budget)]


def expected_tokens(name, s, budget, px):
    """visual tokens the view should give, from grid_shape alone (checked against the processor)."""
    return sum(w * h for w, h in (grid_shape(r[2] - r[0], r[3] - r[1], t, px) for r, t in regions(name, s, budget)))
