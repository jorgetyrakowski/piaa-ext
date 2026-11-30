"""Label-free calibration / fusion of the two PIAA branches.

Everything is fitted on the *unlabeled* train split; train labels are only used (a) to choose among
variants and (b) for a supervised upper bound (per-class logistic regression), clearly marked.

  python -m explore.calib voc07 voc12 coco nus
"""
import json
import sys

import torch
import torch.nn.functional as F

from piaa_ext import aggregate as agg
from piaa_ext.datasets import label_matrix
from piaa_ext.metrics import ap_per_class
from piaa_ext.run import cls_logits
from piaa_ext.summ import summaries

DEV = "cuda"


def load(ds, split):
    s = summaries(ds, split)
    c = cls_logits(ds, f"{ds}_{split}").cpu()
    y = label_matrix(f"{ds}_{split}")
    v = s.pop("valid")
    if v is not None and not v.all():
        s = {k: x[v] for k, x in s.items()}
        c, y = c[v], y[v]
    s = {k: x.to(DEV).float() for k, x in s.items()}
    return s, c.to(DEV).float(), y.to(DEV)


# ---------------------------------------------------------------- per-image normalisation
def center(x):
    return x - x.mean(1, keepdim=True)


def stdz(x):
    return (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-6)


def lsm(x, T):
    return F.log_softmax(x * T, dim=1)


# ---------------------------------------------------------------- 2-component GMM per class, batched
class GMM:
    """Per-class 2-component full-covariance Gaussian mixture on D features, fit by EM (label-free)."""

    def __init__(self, iters=150, init_q=0.9, reg=1e-4):
        self.iters, self.init_q, self.reg = iters, init_q, reg

    def fit(self, X):  # X [N,C,D]
        X = X.permute(1, 0, 2).contiguous()  # [C,N,D]
        self.m, self.s = X.mean(1, keepdim=True), X.std(1, keepdim=True).clamp_min(1e-6)
        Z = (X - self.m) / self.s
        C, N, D = Z.shape
        u = Z.sum(-1)
        r1 = (u >= u.quantile(self.init_q, dim=1, keepdim=True)).float()  # init: top 10% = positive
        R = torch.stack([1 - r1, r1], -1)  # [C,N,2]
        eye = torch.eye(D, device=Z.device)
        for _ in range(self.iters):
            nk = R.sum(1).clamp_min(1e-6)  # [C,2]
            self.pi = nk / N
            self.mu = torch.einsum("cnk,cnd->ckd", R, Z) / nk[..., None]
            d = Z[:, :, None, :] - self.mu[:, None]  # [C,N,2,D]
            self.cov = torch.einsum("cnk,cnkd,cnke->ckde", R, d, d) / nk[..., None, None] + self.reg * eye
            ll = self._ll(Z)
            R = torch.softmax(ll, -1)
        # positive component = larger mean of summed z-features
        self.pos = (self.mu.sum(-1)[:, 1] >= self.mu.sum(-1)[:, 0]).long()  # [C]
        return self

    def _ll(self, Z):
        d = Z[:, :, None, :] - self.mu[:, None]
        L = torch.linalg.cholesky(self.cov)  # [C,2,D,D]
        sol = torch.linalg.solve_triangular(L[:, None], d[..., None], upper=False).squeeze(-1)
        logdet = 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
        return self.pi.log()[:, None] - 0.5 * (sol ** 2).sum(-1) - 0.5 * logdet[:, None]

    def score(self, X):  # log posterior odds of the positive component, [N,C]
        Z = (X.permute(1, 0, 2) - self.m) / self.s
        ll = self._ll(Z)
        idx = self.pos[:, None, None].expand(-1, ll.shape[1], 1)
        lp = ll.gather(-1, idx).squeeze(-1)
        ln = ll.gather(-1, 1 - idx).squeeze(-1)
        return (lp - ln).T


def logreg_upper(Xtr, ytr, Xte, iters=300):
    """Supervised per-class logistic regression on train labels (UPPER BOUND, not training-free)."""
    m, s = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True).clamp_min(1e-6)
    A, B = (Xtr - m) / s, (Xte - m) / s  # [N,C,D]
    C, D = A.shape[1], A.shape[2]
    w = torch.zeros(C, D, device=DEV, requires_grad=True)
    b = torch.zeros(C, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")
    yt = ytr.float()

    def closure():
        opt.zero_grad()
        z = (A * w).sum(-1) + b
        loss = F.binary_cross_entropy_with_logits(z, yt) + 1e-4 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return (B * w).sum(-1) + b


# ---------------------------------------------------------------- variants
def feats(S, c, kind):
    p, pl = S["pmax"], S["pmax"].clamp_min(1e-8).log()
    if kind == "raw":
        return [p, c]
    if kind == "rawlog":
        return [pl, c]
    if kind == "center":
        return [center(p), center(c)]
    if kind == "centerlog":
        return [center(pl), center(c)]
    if kind == "stdz":
        return [stdz(p), stdz(c)]
    if kind == "stdzlog":
        return [stdz(pl), stdz(c)]
    if kind == "raw+center":
        return [p, c, center(p), center(c)]
    if kind == "raw+stdz":
        return [p, c, stdz(p), stdz(c)]
    if kind == "upT":  # upstream-style log-softmax features with the VOC temperatures
        return [lsm(p, 200), lsm(c, 80)]
    raise ValueError(kind)


KINDS = ["raw", "rawlog", "center", "centerlog", "stdz", "stdzlog", "raw+center", "raw+stdz", "upT"]


def run(ds):
    Str, ctr, ytr = load(ds, "train")
    Ste, cte, yte = load(ds, "test")
    t = agg.UPSTREAM_TEST_TEMPS[ds]
    out = {}

    def ev(name, ftr, fte):
        out[name] = dict(train=float(ap_per_class(ftr, ytr).nanmean()), test=float(ap_per_class(fte, yte).nanmean()))

    sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
    ev("U  upstream (per-dataset temps)", 0.9 * sp(Str["pmax"], t["patch"]) + 0.1 * sp(ctr, t["cls"]),
       0.9 * sp(Ste["pmax"], t["patch"]) + 0.1 * sp(cte, t["cls"]))
    ev("U1 upstream (single VOC config)", 0.9 * sp(Str["pmax"], 200) + 0.1 * sp(ctr, 80),
       0.9 * sp(Ste["pmax"], 200) + 0.1 * sp(cte, 80))
    for kind in KINDS:
        Xtr, Xte = torch.stack(feats(Str, ctr, kind), -1), torch.stack(feats(Ste, cte, kind), -1)
        g = GMM().fit(Xtr)
        ev(f"G  GMM[{kind}]", g.score(Xtr), g.score(Xte))
        # naive-Bayes: independent 1-D GMM per feature, sum of log-odds
        if Xtr.shape[-1] == 2:
            gs = [GMM().fit(Xtr[..., i:i + 1]) for i in range(2)]
            ev(f"NB GMM1d-sum[{kind}]", sum(gi.score(Xtr[..., i:i + 1]) for i, gi in enumerate(gs)),
               sum(gi.score(Xte[..., i:i + 1]) for i, gi in enumerate(gs)))
        # plain z-sum (per-class z on train, equal weights)
        m, s = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True)
        ev(f"Z  zsum[{kind}]", ((Xtr - m) / s).sum(-1), ((Xte - m) / s).sum(-1))
        ev(f"SUP logreg[{kind}] (train labels!)", logreg_upper(Xtr, ytr, Xtr), logreg_upper(Xtr, ytr, Xte))
    for k, r in out.items():
        print(f"{ds:6s} {k:42s} train={r['train']:6.2f} test={r['test']:6.2f}", flush=True)
    return out


if __name__ == "__main__":
    allres = {ds: run(ds) for ds in sys.argv[1:]}
    with open("results/calib_round1.json", "w") as f:
        json.dump(allres, f, indent=1)
