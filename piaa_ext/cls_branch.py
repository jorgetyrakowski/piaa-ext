"""What the whole image says: the [CLS] branch.

  local [CLS]   (global + max or mean over the crop [CLS] cosines) / 2, from the crop pass (free with SC-CLIP's trunk)
  ensemble      weighted average with the global cosines of CLIP-L/14, EVA02-L/14 and SigLIP2-SO400M
                (optionally a local SigLIP2 view); weights from a small grid chosen on train
  [CLS] head    a GDA classifier on [CLS ; mean patch], fitted on the top pseudo-positive training images of each
                class, rescaled to the cosine's spread; the global part becomes 0.75 cos + 0.25 s'
"""
import os

import numpy as np
import torch

from .config import CACHE
from .data import valid_mask

HEAD_RHO, HEAD_B = 0.5, 0.25
SV_NAMES = ("cached", "local_c", "local_c3")  # SigLIP2 views tried by the ensemble
W4 = [(0.25, 0.25, 0.5, 0), (0, 0, 0.5, 0.5), (0.25, 0.25, 0.25, 0.25), (0.2, 0.2, 0.3, 0.3), (0, 0, 0, 1),
      (0.25, 0, 0.25, 0.5), (0, 0, 1, 0)]  # weights of (B/16, CLIP-L/14, EVA02-L/14, SigLIP2)


def ext_cls(ds, s, tag):
    """Global image-text cosines of an extra encoder (L14, EVAL14, SIGLIP2) -> [N, C] on GPU."""
    t = torch.load(os.path.join(CACHE, "text", f"{ds}_{tag}.pt")).cuda().float()
    c = torch.from_numpy(np.load(os.path.join(CACHE, f"cls_{tag}", f"{ds}_{s}.npy"))).cuda().float() @ t.T
    m = valid_mask(f"{ds}_{s}")
    return c[m.cuda()] if m is not None else c


def siglip_views(ds, s, cached):
    """SigLIP2 views: global (cached), (global + max over a 2x2 grid) / 2 and (2 global + max) / 3."""
    t = torch.load(os.path.join(CACHE, "text", f"{ds}_SIGLIP2.pt")).cuda().float()
    V = torch.from_numpy(np.load(os.path.join(CACHE, "cls_SIGLIP2loc", f"{ds}_{s}.npy"))).cuda().float() @ t.T  # [N,5,C]
    m = valid_mask(f"{ds}_{s}")
    if m is not None:
        V = V[m.cuda()]
    lm = V[:, 1:].amax(1)
    return {"local_c": (cached + lm) / 2, "local_c3": (2 * cached + lm) / 3}


def spread_factor(s_pool, cos_pool):
    """r such that (s - mean s) r + mean cos has the cosine's across-class std."""
    centred = s_pool[:20000] - s_pool.mean(0)
    offset, target = cos_pool.mean(0), float(cos_pool.std(1).mean())
    f = lambda r: float((centred * r + offset).std(1).mean())  # noqa: E731
    lo, hi = 0.0, 1e-3
    while f(hi) < target:
        hi *= 2
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return hi


def cls_head(z_fit, S_fit, n_c, z_list, cos_fit):
    """Self-trained [CLS] head. z = [cls ; mean patch]; S_fit = baseline fused score on the fitting images."""
    mean = z_fit.mean(0)
    zf = z_fit - mean
    k = (HEAD_RHO * n_c.double()).round().long().clamp_min(16)
    order = torch.argsort(S_fit, dim=0, descending=True, stable=True)
    pos = [order[:int(k[c]), c] for c in range(S_fit.shape[1])]
    mus = torch.stack([zf[p].double().mean(0) for p in pos])
    d = zf.shape[1]
    Ssum, n = torch.zeros(d, d, dtype=torch.float64, device=zf.device), 0
    for c, p in enumerate(pos):
        r = (zf[p] - mus[c].float()).double()
        Ssum += r.T @ r
        n += len(p)
    Ssum /= n - 1
    lam = d / (d + n - 1)
    P = torch.linalg.pinv((1 - lam) * Ssum + lam * Ssum.trace() / d * torch.eye(d, dtype=torch.float64, device=zf.device))
    MP = mus @ P
    W, b = MP.T.float(), (-0.5 * (MP * mus).sum(1)).float()
    s_pool = zf @ W + b
    r = spread_factor(s_pool, cos_fit)
    return [((z - mean) @ W + b - s_pool.mean(0)) * r + cos_fit.mean(0) for z in z_list]
