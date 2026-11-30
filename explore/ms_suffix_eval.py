"""Compare multi-scale summaries produced with an alternative classifier/grid (file suffix) vs the default.
Selection of temps on VOC07 train per variant; report test.  python -m explore.ms_suffix_eval voc07 _msall"""
import itertools, sys, numpy as np, torch
from explore.ms_select import ev, ms_load, sp
from piaa_ext.extract import CACHE
from piaa_ext.run import UPSTREAM_LEARN_TEMP

def scales(nv):
    out, k, g = {}, 0, 1
    while k < nv:
        out[g] = slice(k, k + g * g); k += g * g; g += 1
    return out

def load(ds, split, suf):
    S, c, y, P, L = ms_load(ds, split)
    if suf:
        z = np.load(f"{CACHE}/ms/scclip/{ds}_{split}_K512_T{UPSTREAM_LEARN_TEMP[ds]:g}{suf}.npz")
        P, L = torch.from_numpy(z["pmax"]).cuda().float(), torch.from_numpy(z["cls"]).cuda().float()
    return S, c, y, P, L

def variants(P, L):
    sc = scales(P.shape[1])
    cl = (L[:, 0] + L[:, 1:].amax(1)) / 2
    pv = {"view0": P[:, 0], "mean_g max_g": torch.stack([P[:, s].amax(1) for s in sc.values()]).mean(0), "max_all": P.amax(1)}
    return pv, cl

def main(ds, suf):
    for tag in ("", suf):
        rtr, rte = {}, {}
        for split, r in (("train", rtr), ("test", rte)):
            try:
                S, c, y, P, L = load(ds, split, tag)
            except FileNotFoundError:
                continue
            pv, cl = variants(P, L)
            for n, p in pv.items():
                for Tp, Tc in itertools.product((50, 100, 200, 400), (20, 40, 80)):
                    r[(n, Tp, Tc)] = ev(0.9 * sp(p, Tp) + 0.1 * sp(cl, Tc), y)
                r[(n, "patch")] = ev(p, y)
        for n in ("view0", "mean_g max_g", "max_all"):
            if rtr:
                k = max((k for k in rtr if k[0] == n and k[1] != "patch"), key=rtr.get)
            else:
                k = (n, 100, 40)
            print(f"{ds} {tag or 'default':8s} views={P.shape[1]:2d} {n:13s} cfg={k[1:]} train={rtr.get(k, float('nan')):6.2f} test={rte[k]:6.2f} patch-only test={rte[(n, 'patch')]:6.2f}", flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
