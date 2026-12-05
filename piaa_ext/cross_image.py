"""Using the other images: k-NN score propagation and global class prototypes over the unlabeled training pool.

Both use SigLIP2 image embeddings and no labels. Inductive: neighbours always come from the training pool, and on
train an image is never its own neighbour.
  k-NN       S' = (1 - a) S + a * sum_j w_j S(x_j),   w uniform or softmax(sim / tau) over the k nearest images
  prototypes mu_c = mean embedding of the 256 training images that score highest for c;
             S'' = (1 - lambda) S' + lambda softmax(T_v cos(e, mu_c))
"""
import itertools
import os

import numpy as np
import torch
import torch.nn.functional as F

from .config import CACHE
from .data import valid_mask
from .metrics import mAP

KS, AS, TAUS = (20, 50, 100, 200), (0.0, 0.1, 0.2, 0.3, 0.4, 0.5), (0.03, 1e9)
KMAX = 200
LAMS, TVS = (0.0, 0.05, 0.1, 0.2, 0.3), (2, 5, 10, 20)
sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731


def emb(ds, s, tag="SIGLIP2"):
    """L2-normalised cached global image embeddings -> [N, D] on GPU."""
    e = torch.from_numpy(np.load(os.path.join(CACHE, f"cls_{tag}", f"{ds}_{s}.npy"))).cuda().float()
    m = valid_mask(f"{ds}_{s}")
    if m is not None:
        e = e[m.cuda()]
    return F.normalize(e, dim=-1)


def knn(q, k, loo, chunk=4096, kmax=KMAX):
    """Top-kmax cosine neighbours of q among k. loo: q and k are the same set, exclude self."""
    vals, idx = [], []
    for st in range(0, q.shape[0], chunk):
        sim = q[st:st + chunk] @ k.T
        if loo:
            r = torch.arange(st, min(st + chunk, q.shape[0]), device=q.device)
            sim[r - st, r] = -2
        t = sim.topk(kmax, -1)
        vals.append(t.values)
        idx.append(t.indices)
    return torch.cat(vals), torch.cat(idx)


def smooth(s_q, s_pool, vals, idx, k, a, tau):
    w = F.softmax(vals[:, :k] / tau, -1) if tau < 1e8 else torch.full_like(vals[:, :k], 1.0 / k)
    nb = torch.cat([torch.einsum("nk,nkc->nc", w[st:st + 16384], s_pool[idx[st:st + 16384, :k]])
                    for st in range(0, w.shape[0], 16384)])  # row chunks: bounded memory
    return (1 - a) * s_q + a * nb


def propagate(X, nn_tr, nn_te, Y):
    """k-NN propagation with (k, a, tau) chosen on train -> ({split: scores}, config)."""
    kb = max(itertools.product(KS, AS, TAUS), key=lambda k: mAP(smooth(X["train"], X["train"], *nn_tr, *k), Y["train"]))
    return {"train": smooth(X["train"], X["train"], *nn_tr, *kb), "test": smooth(X["test"], X["train"], *nn_te, *kb)}, kb


def prototypes(X, Et, Y, K=256):
    """Global prototypes with (lambda, T_v) chosen on train -> ({split: scores}, config)."""
    Etr, src = Et["train"], X["train"]
    idx = src.topk(min(K, Etr.shape[0] // 2), 0).indices  # [K, C]
    mu = F.normalize(Etr[idx].mean(0), dim=-1)            # [C, D]
    V = {s: Et[s] @ mu.T for s in Y}
    kc = max(itertools.product(LAMS, TVS), key=lambda k: mAP((1 - k[0]) * X["train"] + k[0] * sp(V["train"], k[1]), Y["train"]))
    return {s: (1 - kc[0]) * X[s] + kc[0] * sp(V[s], kc[1]) for s in Y}, kc
