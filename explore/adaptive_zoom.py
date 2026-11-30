"""B2: adaptive zoom, simulated on cached 30-view summaries (cache/msf/<ds>_<split>_g1234).

Budget m local crops per image (+ the global view). Which crops: decided from the GLOBAL view only (label-free),
using its 14x14 GDA patch map (cache/maps/scclip, same field of view as the 672 center crop).
Region scores (per candidate crop):
  peak    max over patches & classes of the GDA prob inside the region (zoom where something is)
  ent     mean patch entropy in the region (zoom where it is ambiguous)
  peak2   2nd-largest class prob max inside the region (secondary objects)
  random  control
Patch score per class = max over {global} U selected crops; CLS = (global + max over selected crops)/2.
Temps (Tp,Tc) chosen on train for every (rule, m); report test.

  python -m explore.adaptive_zoom voc07 coco
"""
import itertools
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from piaa_ext import aggregate as agg
from piaa_ext.datasets import label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.run import UPSTREAM_LEARN_TEMP, load_valid

GRIDS = (1, 2, 3, 4)
TEXT_LT = {"voc07": ("single", 100.0), "voc12": ("single", 100.0), "coco": ("single", 0.1), "nus": ("single", 100.0)}
TPS, TCS = (100, 200, 400, 800), (10, 20, 40, 80)
sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731


def regions():
    """List of (view_index, row0, row1, col0, col1) on the 14x14 global patch grid, for every local crop."""
    out, k = [], 0
    for g in GRIDS:
        for i in range(g):
            for j in range(g):
                if g > 1:
                    out.append((k, math.floor(14 * i / g), math.ceil(14 * (i + 1) / g),
                                math.floor(14 * j / g), math.ceil(14 * (j + 1) / g)))
                k += 1
    return out


@torch.no_grad()
def region_scores(ds, split, chunk=512):
    lt = UPSTREAM_LEARN_TEMP[ds]
    maps = np.load(os.path.join(CACHE, "maps", "scclip", f"{ds}_{split}_K512_T{lt:g}.npy"), mmap_mode="r")
    R = regions()
    out = {k: [] for k in ("peak", "ent", "peak2")}
    for s in range(0, maps.shape[0], chunk):
        p = F.softmax(torch.from_numpy(np.ascontiguousarray(maps[s:s + chunk])).cuda().float() / agg.GDA_TEMP, -1)
        p = p.view(p.shape[0], 14, 14, -1)
        ent = -(p * p.clamp_min(1e-12).log()).sum(-1)  # [n,14,14]
        pk, pk2, en = [], [], []
        for (_, r0, r1, c0, c1) in R:
            sub = p[:, r0:r1, c0:c1].flatten(1, 2)  # [n,P',C]
            cm = sub.amax(1)  # [n,C] per-class max in region
            top2 = cm.topk(2, dim=-1).values
            pk.append(top2[:, 0])
            pk2.append(top2[:, 1])
            en.append(ent[:, r0:r1, c0:c1].flatten(1).mean(1))
        out["peak"].append(torch.stack(pk, 1))
        out["peak2"].append(torch.stack(pk2, 1))
        out["ent"].append(torch.stack(en, 1))
    return {k: torch.cat(v) for k, v in out.items()}, torch.tensor([r[0] for r in R])


def load_views(ds, split):
    t, lt = TEXT_LT[ds]
    d = os.path.join(CACHE, "msf", f"{ds}_{split}_g1234")
    P = torch.from_numpy(np.load(os.path.join(d, f"pmax_{t}_T{lt:g}.npy"))).cuda()
    L = torch.from_numpy(np.load(os.path.join(d, f"cls_{t}.npy"))).cuda()
    return P, L


def evaluate(ds):
    res = {}
    for split in ("train", "test"):
        P, L = load_views(ds, split)
        y = label_matrix(f"{ds}_{split}").cuda()
        RS, vidx = region_scores(ds, split)
        v = load_valid(f"{ds}_{split}")
        if v is not None and not v.all():
            m = torch.from_numpy(v).cuda()
            P, L, y = P[m], L[m], y[m]
            RS = {k: x[m] for k, x in RS.items()}
        N = P.shape[0]
        vidx = vidx.cuda()
        g = torch.Generator(device="cuda").manual_seed(0)
        RS["random"] = torch.rand(N, len(vidx), device="cuda", generator=g)
        RS["low-peak"] = -RS["peak"]
        scale_of = torch.tensor([1 if k < 1 else 2 if k < 5 else 3 if k < 14 else 4 for k in vidx.tolist()], device="cuda")
        cand_sets = {"all": None, "g3": scale_of == 3, "g4": scale_of == 4}
        rules = []
        for cs, rule in itertools.product(cand_sets, ("peak", "peak2", "random")):
            rules.append((f"{rule}@{cs}", rule, cs, False))
        rules += [(f"2x2+{r}@g4", r, "g4", True) for r in ("peak", "peak2", "random")]
        rules += [(f"2x2+{r}@g3", r, "g3", True) for r in ("peak", "random")]
        for (name, rule, cs, hyb), m in itertools.product(rules, (1, 2, 4, 8)):
            sc = RS[rule].clone()
            if cand_sets[cs] is not None:
                sc[:, ~cand_sets[cs]] = -1e9
            sel = vidx[sc.topk(m, dim=1).indices]  # [N,m] view indices
            if hyb:
                sel = torch.cat([torch.arange(1, 5, device="cuda").expand(N, 4), sel], 1)
            rule = name
            Pm = torch.gather(P, 1, sel.unsqueeze(-1).expand(-1, -1, P.shape[-1])).float()
            Lm = torch.gather(L, 1, sel.unsqueeze(-1).expand(-1, -1, L.shape[-1])).float()
            p = torch.maximum(P[:, 0].float(), Pm.amax(1))
            c = (L[:, 0].float() + Lm.amax(1)) / 2
            for Tp, Tc in itertools.product(TPS, TCS):
                res.setdefault((rule, m, Tp, Tc), {})[split] = float(ap_per_class(0.9 * sp(p, Tp) + 0.1 * sp(c, Tc), y).nanmean())
        # fixed references with the same aggregation
        for name, views in (("global only", [0]), ("fixed 2x2 (4)", list(range(1, 5))), ("fixed 14", list(range(1, 14))),
                            ("all 30", list(range(1, 30)))):
            Pm, Lm = P[:, views].float(), L[:, views].float()
            p = torch.maximum(P[:, 0].float(), Pm.amax(1))
            c = (L[:, 0].float() + Lm.amax(1)) / 2 if views != [0] else L[:, 0].float()
            for Tp, Tc in itertools.product(TPS, TCS):
                res.setdefault((name, len(views) if views != [0] else 0, Tp, Tc), {})[split] = \
                    float(ap_per_class(0.9 * sp(p, Tp) + 0.1 * sp(c, Tc), y).nanmean())
        del P, L
    rows = {}
    for k, r in res.items():
        key = k[:2]
        if key not in rows or r["train"] > rows[key][0]:
            rows[key] = (r["train"], r["test"], k[2:])
    print(f"\n{ds}: (budget = number of local crops besides the global view; temps chosen on train)")
    for key in sorted(rows, key=lambda x: (x[1], str(x[0]))):
        tr, te, T = rows[key]
        print(f"  {str(key[0]):16s} m={key[1]:2d}  train={tr:6.2f}  test={te:6.2f}  temps={T}", flush=True)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        evaluate(d)
