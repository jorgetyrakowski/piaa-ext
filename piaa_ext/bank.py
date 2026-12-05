"""Which patches the classifier learns from: the diverse patch bank and context subtraction.

Diverse bank: for each unlabeled training image n and class c, keep only the lowest-entropy patch whose text
prediction is c. Class c keeps K_c = clip(n_c, 16, 8192) such patches, where n_c is the number of training images
whose baseline prediction is c. A plain-mean GDA with the baseline's shrinkage is fitted (no Stage II), and its
logits are rescaled so that their spread across classes matches the baseline's on a fixed sample of patches.

Context subtraction: x_i -> norm(x_i - beta * mean patch of the image), before banking and at test time.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .pvcl import TEXT_TEMP

KMIN, KMAX = 16, 8192
BANK_BETAS = (0.0, 0.5)   # context-subtraction strengths tried for the diverse bank
GDA_T = 500.0             # patch probabilities = softmax(GDA logits / 500), as in PIAA's test.py


def sub(x, beta):
    """Context subtraction on [..., P, D] patch features."""
    return x if beta == 0 else F.normalize(x - beta * x.mean(1, keepdim=True), dim=-1)


def gda_closed(feats, labels, C, fallback, lam):
    """Plain-mean GDA; shared covariance shrunk as (1 - lam) S + lam tr(S)/D I; uniform prior."""
    D = feats.shape[1]
    sums = torch.zeros(C, D, dtype=torch.float64, device=feats.device)
    cnt = torch.zeros(C, dtype=torch.float64, device=feats.device)
    sums.index_add_(0, labels, feats.double())
    cnt += torch.bincount(labels, minlength=C).double()
    mus = fallback.double().clone()
    have = cnt > 0
    mus[have] = sums[have] / cnt[have, None]
    R = feats.double() - mus[labels]
    S = (R.T @ R - torch.outer(R.sum(0), R.sum(0)) / len(R)) / (len(R) - 1)
    P = torch.linalg.pinv((1 - lam) * S + lam * S.trace() / D * torch.eye(D, dtype=torch.float64, device=feats.device))
    MP = mus @ P
    return MP.T.float().contiguous(), (-0.5 * (MP * mus).sum(1) + np.log(1.0 / C)).float(), cnt


def spread(W, b, xs, cols=None):
    """Mean across-class standard deviation of the logits on a patch sample."""
    lg = xs @ W + b
    if cols is not None:
        lg = lg[:, cols]
    return float(lg.std(-1).mean())


class DiverseBankCollector:
    """Per class, the (up to KMAX) lowest-entropy candidates, one per image (its best patch for that class)."""

    def __init__(self, text):
        self.text, self.C = text, text.shape[0]
        self.ent, self.feat = [None] * self.C, [None] * self.C

    @torch.no_grad()
    def update(self, x):  # x [B, P, D] normalised (context-subtracted if needed)
        B, P, D = x.shape
        f = x.reshape(-1, D)
        pr = F.softmax(f @ self.text.T * TEXT_TEMP, -1)
        ent = -(pr * pr.clamp_min(1e-10).log()).sum(-1)
        pred = pr.argmax(-1)
        group = torch.arange(B, device=x.device).repeat_interleave(P) * self.C + pred
        by_ent = torch.argsort(ent, stable=True)
        order = by_ent[torch.argsort(group[by_ent], stable=True)]
        g = group[order]
        first = torch.ones_like(g, dtype=torch.bool)
        first[1:] = g[1:] != g[:-1]
        sel = order[first]
        for c in pred[sel].unique().tolist():
            i = sel[pred[sel] == c]
            e, ff = ent[i], f[i].half()
            if self.ent[c] is not None:
                e, ff = torch.cat([self.ent[c], e]), torch.cat([self.feat[c], ff])
            o = torch.argsort(e, stable=True)[:KMAX]
            self.ent[c], self.feat[c] = e[o], ff[o]


def diverse_bank_head(col, n_c, base, xs_bank, xs0):
    """Classifier from a collector. base = dict(W, b, mus, n0, has) of the baseline (fallback means, shrinkage,
    scale); xs_bank / xs0: the same patch sample with / without context subtraction."""
    C = col.C
    K = n_c.double().round().long().clamp(KMIN, KMAX)
    fs, ls = [], []
    for c in range(C):
        if col.feat[c] is not None:
            x = col.feat[c][:int(K[c])].float()
            fs.append(x)
            ls.append(torch.full((len(x),), c, dtype=torch.long, device=x.device))
    feats, labels = torch.cat(fs), torch.cat(ls)
    lam = feats.shape[1] / (feats.shape[1] + base["n0"] - 1)
    W, b, cnt = gda_closed(feats, labels, C, base["mus"], lam)
    cols = (cnt > 0) & base["has"]
    k = spread(base["W"], base["b"], xs0, cols) / spread(W, b, xs_bank, cols)
    return W * k, b * k, dict(patches=int(cnt.sum()), empty=int((cnt == 0).sum()), scale=round(k, 4))
