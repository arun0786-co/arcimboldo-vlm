"""model probes. every probe returns, per (stimulus, resolution), the scores needed by metrics.py.

clip: zero-shot logits over the 10 animal and 5 food labels (prompt ensemble).
dinov2: nearest class centroid on cls features, with gray solid silhouettes of the other silhouettes as
the reference set (leave one silhouette out). no text, so no part report.
"""
import numpy as np
import torch
from PIL import Image

from .coco import ANIMALS, FOODS
from .stimuli import downsample

LABELS = ANIMALS + FOODS
TEMPLATES = ("a photo of a {}.", "a picture of a {}.", "an image of a {}.")

# input geometry of each probe: the side the processor resizes to before the crop, and the patch side
GEOMETRY = {"clip-b32": {"resize": 224, "patch": 32}, "clip-b16": {"resize": 224, "patch": 16},
            "dinov2-s": {"resize": 256, "patch": 14}}
CLIP_REPOS = {"clip-b32": "openai/clip-vit-base-patch32", "clip-b16": "openai/clip-vit-base-patch16"}


def load_images(paths, r):
    return [downsample(Image.open(p).convert("RGB"), r) for p in paths]


class Clip:
    def __init__(self, name="clip-b32", device="cpu"):
        from transformers import CLIPModel, CLIPProcessor
        self.name, repo = name, CLIP_REPOS[name]
        self.model = CLIPModel.from_pretrained(repo, local_files_only=True).eval().to(device)
        self.proc = CLIPProcessor.from_pretrained(repo, local_files_only=True)
        self.device = device
        with torch.no_grad():
            embs = []
            for t in TEMPLATES:
                tok = self.proc(text=[t.format(c) for c in LABELS], return_tensors="pt", padding=True).to(device)
                e = self._feat(self.model.get_text_features(**tok))
                embs.append(e / e.norm(dim=-1, keepdim=True))
            text = torch.stack(embs).mean(0)
            self.text = text / text.norm(dim=-1, keepdim=True)

    @staticmethod
    def _feat(out):
        return out if torch.is_tensor(out) else out.pooler_output

    @torch.no_grad()
    def logits(self, images, batch=64):
        out = []
        for i in range(0, len(images), batch):
            px = self.proc(images=images[i:i + batch], return_tensors="pt")["pixel_values"].to(self.device)
            e = self._feat(self.model.get_image_features(pixel_values=px))
            e = e / e.norm(dim=-1, keepdim=True)
            out.append((100.0 * e @ self.text.T).float().cpu())
        return torch.cat(out).numpy()


class Dino:
    name = "dinov2-s"

    def __init__(self, repo="facebook/dinov2-small", device="cpu"):
        from transformers import AutoImageProcessor, AutoModel
        self.model = AutoModel.from_pretrained(repo, local_files_only=True).eval().to(device)
        self.proc = AutoImageProcessor.from_pretrained(repo, local_files_only=True)
        self.device = device

    @torch.no_grad()
    def features(self, images, batch=64):
        out = []
        for i in range(0, len(images), batch):
            px = self.proc(images=images[i:i + batch], return_tensors="pt")["pixel_values"].to(self.device)
            e = self.model(pixel_values=px).last_hidden_state[:, 0]
            out.append((e / e.norm(dim=-1, keepdim=True)).float().cpu())
        return torch.cat(out).numpy()


def tiles(img, k=2):
    """split a square image into k x k tiles (the fixed-grid tiling that high-res vlm front ends use)."""
    t = img.width // k
    return [img.crop((x * t, y * t, (x + 1) * t, (y + 1) * t)) for y in range(k) for x in range(k)]


def view(img, mode):
    """the images a probe sees for one stimulus: [downsampled image] for an int resolution, or the 2x2
    tiles of the 448 render for mode "tile2"."""
    return tiles(img, 2) if mode == "tile2" else [downsample(img, mode)]


def centroid_scores(feats, ref_feats, ref_cls, ref_sil, test_cls, test_sil, classes=ANIMALS):
    """cosine similarity of each test feature to each class centroid, where the centroid of the test
    item's own class leaves out the reference with the same (class, silhouette). returns (n, len(classes))."""
    ref_cls, ref_sil = np.asarray(ref_cls), np.asarray(ref_sil)
    out = np.zeros((len(feats), len(classes)))
    for j, c in enumerate(classes):
        for i, f in enumerate(feats):
            keep = ref_cls == c
            if test_cls[i] == c:
                keep &= ref_sil != test_sil[i]
            cen = ref_feats[keep].mean(0)
            out[i, j] = f @ cen / np.linalg.norm(cen)
    return out
