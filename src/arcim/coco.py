"""coco val2017 masks and cutouts, fetched piece by piece.

only instances_val2017.json is read out of the annotations zip, using http range requests, so the
other ~230 mb of the zip are never downloaded. images are fetched one at a time by url.
"""
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ANN_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANN_MEMBER = "annotations/instances_val2017.json"
IMG_URL = "http://images.cocodataset.org/val2017/{}"

ANIMALS = ["cow", "horse", "sheep", "elephant", "bear", "zebra", "giraffe", "dog", "cat", "bird"]
FOODS = ["banana", "apple", "orange", "broccoli", "carrot"]


class RangeFile(io.RawIOBase):
    """read-only, seekable file over http range requests. enough for zipfile to read one member."""

    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.fetched = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        self.pos += len(data)
        self.fetched += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def fetch_annotations(dest):
    """write instances_val2017.json to dest (a directory) unless it is already there. returns its path."""
    dest = Path(dest)
    out = dest / "instances_val2017.json"
    if out.exists():
        return out
    dest.mkdir(parents=True, exist_ok=True)
    rf = RangeFile(ANN_ZIP)
    with zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 20)) as z:
        info = z.getinfo(ANN_MEMBER)
        print(f"member {ANN_MEMBER}: {info.compress_size / 1e6:.1f} mb compressed, {info.file_size / 1e6:.1f} mb")
        tmp = out.with_suffix(".part")
        with z.open(info) as src, open(tmp, "wb") as dst:
            while chunk := src.read(1 << 22):
                dst.write(chunk)
        tmp.rename(out)
    print(f"fetched {rf.fetched / 1e6:.1f} mb of {rf.size / 1e6:.1f} mb")
    return out


class Coco:
    def __init__(self, path):
        d = json.loads(Path(path).read_text())
        self.cats = {c["id"]: c["name"] for c in d["categories"]}
        self.cat_id = {v: k for k, v in self.cats.items()}
        self.images = {im["id"]: im for im in d["images"]}
        self.anns = d["annotations"]


def polygon_mask(segmentation, height, width):
    """rasterize a coco polygon list into a bool mask."""
    m = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(m)
    for poly in segmentation:
        if len(poly) >= 6:
            draw.polygon(list(map(float, poly)), fill=255)
    return np.asarray(m) > 0


def select(coco, name, k, min_area, one_per_image=True, max_polys=1, border=2, min_fill=0.25):
    """the k largest clean instances of a category: polygon (not crowd), at most max_polys pieces (more
    pieces usually means occlusion), bbox not touching the image border (not truncated), and mask area at
    least min_fill of the bbox. deterministic: sorted by area, ties by annotation id."""
    cid = coco.cat_id[name]
    cands = []
    for a in coco.anns:
        if a["category_id"] != cid or a["iscrowd"] or not isinstance(a["segmentation"], list):
            continue
        if len(a["segmentation"]) > max_polys or a["area"] < min_area:
            continue
        im = coco.images[a["image_id"]]
        x, y, w, h = a["bbox"]
        if x < border or y < border or x + w > im["width"] - border or y + h > im["height"] - border:
            continue
        if a["area"] < min_fill * w * h:
            continue
        cands.append(a)
    cands.sort(key=lambda a: (-a["area"], a["id"]))
    out, seen = [], set()
    for a in cands:
        if one_per_image and a["image_id"] in seen:
            continue
        seen.add(a["image_id"])
        out.append(a)
        if len(out) == k:
            break
    return out


def fetch_image(coco, image_id, dest, retries=3):
    """download one val2017 image into dest if missing. returns its path."""
    im = coco.images[image_id]
    path = Path(dest) / im["file_name"]
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(retries):
        try:
            with urllib.request.urlopen(IMG_URL.format(im["file_name"]), timeout=60) as r:
                data = r.read()
            path.write_bytes(data)
            return path
        except OSError:
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))


def instance_mask(coco, ann):
    im = coco.images[ann["image_id"]]
    return polygon_mask(ann["segmentation"], im["height"], im["width"])


def cutout(img, mask, bbox):
    """rgba crop of one instance: rgb from the image, alpha from the mask."""
    x, y, w, h = (int(round(v)) for v in bbox)
    x1, y1 = x + max(w, 1), y + max(h, 1)
    rgb = np.asarray(img.convert("RGB"))[y:y1, x:x1]
    a = (mask[y:y1, x:x1] * 255).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, a]), "RGBA")
