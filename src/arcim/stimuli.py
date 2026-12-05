"""procedural objects made of objects.

a silhouette (bool mask) is split into n compact cells by k-means on its pixel coordinates (a cheap
centroidal voronoi tiling). each cell gets one part cutout, rotated and scaled to cover the cell, pasted
at the cell centroid. by default the parts layer is clipped to the silhouette, so the outline is the
same at every part count and only the part size changes.

conditions
  arranged   parts packed in the animal's silhouette
  scrambled  the same parts (same cutouts, angles and sizes) packed in a disk of equal area
  conflict   parts are cutouts of another animal class, packed in this silhouette
  solid      the silhouette filled with flat gray (shape only)
"""
import numpy as np
from PIL import Image

SIZE = 448


def normalize_mask(mask, size=SIZE, fill=0.8):
    """crop a mask to its bbox and center it in a size x size canvas, longest side = fill * size."""
    ys, xs = np.nonzero(mask)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = fill * size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    m = Image.fromarray((crop * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR)
    out = np.zeros((size, size), bool)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = np.asarray(m) > 127
    return out


def disk_mask(area, size=SIZE):
    """a centered disk with the given pixel area (the scrambled blob)."""
    r = np.sqrt(area / np.pi)
    yy, xx = np.mgrid[:size, :size]
    c = (size - 1) / 2
    return (yy - c) ** 2 + (xx - c) ** 2 <= r * r


def cells(mask, n, seed=0, iters=20, max_points=30000):
    """k-means on the mask's pixel coordinates. returns centroids (n, 2) as (y, x) and the area of each
    cell in pixels (n,). cells that end up empty keep their old centroid and get area 0."""
    rng = np.random.default_rng(seed)
    pts = np.argwhere(mask).astype(np.float32)
    n = min(n, len(pts))
    sample = pts if len(pts) <= max_points else pts[rng.choice(len(pts), max_points, replace=False)]
    cent = sample[rng.choice(len(sample), n, replace=False)].copy()
    for _ in range(iters):
        lab = _assign(sample, cent)
        cnt = np.bincount(lab, minlength=n)
        ok = cnt > 0
        for d in range(2):
            cent[ok, d] = np.bincount(lab, weights=sample[:, d], minlength=n)[ok] / cnt[ok]
    lab = _assign(pts, cent)
    area = np.bincount(lab, minlength=n).astype(np.float64)
    return cent, area


def _assign(pts, cent, chunk=8192):
    out = np.empty(len(pts), np.int64)
    c2 = (cent ** 2).sum(1)
    for i in range(0, len(pts), chunk):
        p = pts[i:i + chunk]
        d = c2[None, :] - 2 * p @ cent.T
        out[i:i + chunk] = d.argmin(1)
    return out


def part_side(mask_area, n):
    """nominal part side in pixels of the 448 canvas: sqrt(silhouette area / n)."""
    return float(np.sqrt(mask_area / n))


def layout(n, n_parts, seed):
    """which cutout, angle and scale jitter goes in each cell. shared by arranged and scrambled so the
    two differ only in where the parts sit."""
    rng = np.random.default_rng(seed)
    return {"part": rng.integers(0, n_parts, n), "angle": rng.uniform(0, 360, n),
            "jitter": rng.uniform(0.9, 1.1, n), "order": rng.permutation(n)}


def pack(mask, parts, n, seed=0, cover=1.4, clip=True, bg=(255, 255, 255)):
    """render parts (list of rgba images) into the mask with n cells. returns an rgb image.
    cover scales each part so its opaque area is cover**2 times the cell area, to leave few gaps."""
    cent, area = cells(mask, n, seed=seed)
    lay = layout(len(cent), len(parts), seed + 1)
    size = mask.shape[0]
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    opaque = [max(1, int((np.asarray(p)[..., 3] > 127).sum())) for p in parts]
    for k in lay["order"]:
        if area[k] == 0:
            continue
        i = lay["part"][k]
        # scale first, then rotate: rotation keeps the opaque area, and small parts rotate fast
        s = np.sqrt(area[k] / opaque[i]) * cover * lay["jitter"][k]
        p = parts[i].resize((max(1, round(parts[i].width * s)), max(1, round(parts[i].height * s))), Image.LANCZOS)
        p = p.rotate(lay["angle"][k], expand=True, resample=Image.BICUBIC)
        y, x = cent[k]
        _paste_clipped(layer, p, x, y)
    arr = np.asarray(layer).copy()
    if clip:
        arr[..., 3] = (arr[..., 3] * mask).astype(np.uint8)
    out = Image.new("RGBA", (size, size), bg + (255,))
    out.alpha_composite(Image.fromarray(arr, "RGBA"))
    return out.convert("RGB")


def _paste_clipped(layer, p, x, y):
    """alpha_composite needs the part inside the canvas, so crop parts that hang over the edge."""
    x0, y0 = int(round(x - p.width / 2)), int(round(y - p.height / 2))
    cx0, cy0 = max(0, -x0), max(0, -y0)
    cx1, cy1 = min(p.width, layer.width - x0), min(p.height, layer.height - y0)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    layer.alpha_composite(p.crop((cx0, cy0, cx1, cy1)), (x0 + cx0, y0 + cy0))


def solid(mask, color, bg=(255, 255, 255)):
    arr = np.empty(mask.shape + (3,), np.uint8)
    arr[:] = bg
    arr[mask] = color
    return Image.fromarray(arr, "RGB")


def mean_color(img, mask):
    return tuple(int(v) for v in np.asarray(img)[mask].mean(0).round())


def downsample(img, r):
    """antialiased downsample of the 448 render to r x r."""
    return img if img.width == r else img.resize((r, r), Image.LANCZOS)
