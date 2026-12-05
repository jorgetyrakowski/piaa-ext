"""Test-time views (rows 3, 6-14). Every view is encoded at SC-CLIP's native patch scale (224 px = 14 patches).

  centre     resize short side 224 + centre crop (upstream preprocess; also the view the banks are built from)
  flip       mirror of centre (row 3, 5, 7); its patch maps are mirrored back before fusion (fusion.unflip)
  c_tiles    2x2 tiles of a 448 centre crop (rows 6-9): a 2x zoom of the centre square
  squash     whole frame resized to 224x224 (rows 12-13; aspect distorted)
  sq_tiles   2x2 tiles of the whole frame resized to 448x448 (rows 12-13)
  native     short side 224, long side kept (rounded to 16 px, aspect capped at 2.5), ~14x20 patches with
             interpolated position embeddings (rows 10, 11, 14)
  nat_tiles  short side 448, 2 x 3 overlapping 224 tiles along the long side (row 14)
The centre square hides 9.3% of COCO positives (box > 50% outside; 5% on VOC): squash / native views see the
full frame. Tile order: row-major (TL, TR, BL, BR for 2x2). Diagonal pair = tiles [0, 3].
"""
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

BIC = transforms.InterpolationMode.BICUBIC
NORM = transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
TT = transforms.Compose([transforms.ToTensor(), NORM])
CENTRE = transforms.Compose([transforms.Resize(224, interpolation=BIC), transforms.CenterCrop(224), TT])
CENTRE448 = transforms.Compose([transforms.Resize(448, interpolation=BIC), transforms.CenterCrop(448), TT])
SQUASH = transforms.Compose([transforms.Resize((224, 224), interpolation=BIC), TT])
SQUASH448 = transforms.Compose([transforms.Resize((448, 448), interpolation=BIC), TT])
GRID = 14


def native(im, short, max_ratio=2.5):
    w, h = im.size
    r = min(max(w, h) / min(w, h), max_ratio)
    long = max(short, int(round(short * r / 16)) * 16)
    return TT(im.resize((long, short) if w >= h else (short, long), Image.BICUBIC))


def tiles_2x2(z):
    return torch.stack([z[:, r:r + 224, c:c + 224] for r in (0, 224) for c in (0, 224)])


def tiles_2x3(z):
    H, W = z.shape[1:]
    if W >= H:
        return torch.stack([z[:, r:r + 224, c:c + 224] for r in (0, 224) for c in np.linspace(0, W - 224, 3).round().astype(int)])
    return torch.stack([z[:, r:r + 224, c:c + 224] for r in np.linspace(0, H - 224, 3).round().astype(int) for c in (0, 224)])


VIEWS = {
    "centre": CENTRE,
    "c_tiles": lambda im: tiles_2x2(CENTRE448(im)),
    "squash": SQUASH,
    "sq_tiles": lambda im: tiles_2x2(SQUASH448(im)),
    "native": lambda im: native(im, 224),
    "nat_tiles": lambda im: tiles_2x3(native(im, 448)),
}
N_TILES = {"c_tiles": 4, "sq_tiles": 4, "nat_tiles": 6}


class MultiView:
    """PIL image -> {view: tensor}; "flip" is derived from "centre" on the GPU, not here."""

    def __init__(self, names):
        self.names = [n for n in names if n != "flip"]

    def __call__(self, im):
        return {n: VIEWS[n](im) for n in self.names}


def collate(batch):
    """piaa_ext ImageList items are (views, ok). "native" has variable shapes: kept as a list."""
    views = [b[0] for b in batch]
    return {k: [v[k] for v in views] if k == "native" else torch.stack([v[k] for v in views]) for k in views[0]}
