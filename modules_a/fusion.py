"""View fusion, [CLS] branch and PAA (test.py) for rows 3-14.

  unflip(maps)        mirror flip-view patch maps back to image coordinates; averaged with the centre maps
                      BEFORE the max over patches (rows 3, 5, 7)
  fuse_views          global views: max; tiles: max over tiles, then fused with the global evidence by
                      "max" ("present anywhere": rows 6, 7, 9-14) or "mean" ((global + tiles) / 2: row 8)
  cls_branch          softmax(Tc cos([CLS], text)); several global views -> mean; local [CLS] (rows 13-14):
                      (global + mean over tile [CLS]) / 2. A MAX over tile [CLS] loses 0.4-1.4 mAP: each tile's
                      softmax must commit to some class, so background tiles add confident false positives.
  paa                 0.1 [CLS] + 0.9 softmax(Tp pooled patch evidence)   (test.py)
"""
import torch

from .views import GRID

ALPHA = 0.9


def unflip(maps):
    B, N, C = maps.shape
    return maps.view(B, GRID, GRID, C).flip(2).reshape(B, N, C)


def fuse_views(globals_, tiles=None, how="max"):
    """globals_: list of [B,C]; tiles: [B,V,C] or None."""
    g = torch.stack(globals_).max(0)[0]
    if tiles is None:
        return g
    t = tiles.max(1)[0]
    return torch.maximum(g, t) if how == "max" else (g + t) / 2


def cls_probs(cls, text_cls, Tc):
    return torch.softmax((cls / cls.norm(dim=-1, keepdim=True)) @ text_cls.T * Tc, dim=-1).float()


def cls_branch(globals_, tiles=None):
    """globals_: list of [B,C] [CLS] probabilities; tiles: [B,V,C] (local [CLS]) or None."""
    c = torch.stack(globals_).mean(0)
    return c if tiles is None else (c + tiles.mean(1)) / 2


def paa(cls, pooled, Tp):
    return (1 - ALPHA) * cls + ALPHA * torch.softmax(pooled * Tp, dim=-1)
