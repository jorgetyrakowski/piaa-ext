"""Class-adaptive scale aggregation (label-free): small-object classes trust the max over fine crops,
large-object classes trust the scale-averaged evidence. Scale prior r_c from the unlabeled train split.

  python -m explore.ms_adaptive voc07 voc12 coco [nus]
"""
import sys

import torch
import torch.nn.functional as F

from explore.ms_select import SC, ev, ms_load, sp
from piaa_ext.summ import summaries


def scale_prior(ds, q=0.95):
    """Mean share of patches won by class c in its pseudo-positive train images (top 5% by pooled score)."""
    s = summaries(ds, "train")
    pooled, frac = s["pmax"].float(), s["frac"].float()
    if s["valid"] is not None and not s["valid"].all():
        pooled, frac = pooled[s["valid"]], frac[s["valid"]]
    pos = pooled >= pooled.quantile(q, dim=0)
    return ((frac * pos).sum(0) / pos.sum(0).clamp_min(1)).cuda()


def main(dss, Tp=100, Tc=40):
    for ds in dss:
        S, c, y, P, L = ms_load(ds, "test")
        cl = (L[:, 0] + L[:, 1:].amax(1)) / 2
        mean_g = torch.stack([P[:, s].amax(1) for s in SC.values()]).mean(0)
        max14 = P.amax(1)
        r = scale_prior(ds)
        lr = r.clamp_min(1e-3).log()
        u = (lr - lr.min()) / (lr.max() - lr.min() + 1e-6)  # 0 = smallest objects .. 1 = largest
        f = lambda p: ev(0.9 * sp(p, Tp) + 0.1 * sp(cl, Tc), y)  # noqa: E731
        line = f"{ds:6s} mean_g={f(mean_g):6.2f} max14={f(max14):6.2f} avg={f((mean_g + max14) / 2):6.2f}"
        for g in (0.5, 1.0):
            w = (1 - u) ** g  # weight on max14
            line += f" | adaptive^{g}={f(w * max14 + (1 - w) * mean_g):6.2f}"
        # data-set level rule: global mean scale prior decides (no per-class)
        print(line + f" | mean scale prior={float(r.mean()):.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
