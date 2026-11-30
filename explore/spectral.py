"""Label-free per-class branch weights from 3 views (spectral meta-learner style, Parisi et al. 2014).

Model per class: z_i = a_i * y~ + noise_i, views conditionally independent given y  ->
cov(z_i,z_j) = a_i a_j  (i!=j)  =>  a_i = sqrt(C_ij C_ik / C_jk).  LDA-optimal weight w_i = a_i/(1-a_i^2).
Views: GDA patch (pmax), [CLS] cosine, SC-CLIP patch-text cosine (max).
"""
import os, sys, torch, torch.nn.functional as F
from explore.calib import load, center, lsm
from piaa_ext import aggregate as agg
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class

def views(ds, sp, S, c, kind):
    pt = torch.load(os.path.join(CACHE, "summ", "scclip", f"{ds}_{sp}_ptext.pt")).cuda().float()
    v = S.get("_valid")
    p, q = S["pmax"], pt[..., 0]
    if kind == "raw": V = [p, c, q]
    elif kind == "center": V = [center(p), center(c), center(q)]
    elif kind == "lsm": V = [lsm(p, 200), lsm(c, 80), lsm(q, 80)]
    return torch.stack(V, -1)  # [N,C,3]

def fit(Vtr):
    m, s = Vtr.mean(0), Vtr.std(0)
    Z = (Vtr - m) / s
    C = torch.einsum("nci,ncj->cij", Z, Z) / Z.shape[0]  # [C,3,3]
    eps = 1e-4
    c01, c02, c12 = C[:, 0, 1].clamp_min(eps), C[:, 0, 2].clamp_min(eps), C[:, 1, 2].clamp_min(eps)
    a = torch.stack([(c01 * c02 / c12).sqrt(), (c01 * c12 / c02).sqrt(), (c02 * c12 / c01).sqrt()], -1).clamp(0.01, 0.95)
    return m, s, a

def score(V, m, s, a, use=(0, 1, 2), mode="lda"):
    Z = (V - m) / s
    w = a / (1 - a ** 2) if mode == "lda" else a
    mask = torch.zeros(3, device=V.device); mask[list(use)] = 1
    return (Z * (w * mask)).sum(-1)

for ds in sys.argv[1:]:
    Str, ctr, ytr = load(ds, "train"); Ste, cte, yte = load(ds, "test")
    t = agg.UPSTREAM_TEST_TEMPS[ds]
    ev = lambda x, y: float(ap_per_class(x, y).nanmean())
    print(f"\n{ds}: upstream tuned test={ev(0.9*F.softmax(Ste['pmax']*t['patch'],1)+0.1*F.softmax(cte*t['cls'],1), yte):.2f}"
          f"  single-config test={ev(0.9*F.softmax(Ste['pmax']*200,1)+0.1*F.softmax(cte*80,1), yte):.2f}")
    for kind in ("raw", "center", "lsm"):
        Vtr, Vte = views(ds, "train", Str, ctr, kind), views(ds, "test", Ste, cte, kind)
        m, s, a = fit(Vtr)
        # sanity: true separation of each view on train (uses labels, diagnostics only)
        Z = (Vtr - m) / s; yf = ytr.float()[..., None]
        pi = yf.mean(0)
        true_a = ((Z * yf).sum(0) / yf.sum(0) - (Z * (1 - yf)).sum(0) / (1 - yf).sum(0)) * (pi * (1 - pi)).sqrt()
        print(f" [{kind}] est a (mean over classes) {a.mean(0).tolist()}  true a {true_a.nanmean(0).tolist()}  "
              f"corr(est,true) per view {[round(float(torch.corrcoef(torch.stack([a[:,i], true_a[:,i]]))[0,1]),2) for i in range(3)]}")
        for use in ((0, 1), (0, 1, 2)):
            for mode in ("lda", "a"):
                print(f"   views={use} w={mode:3s} train={ev(score(Vtr,m,s,a,use,mode), ytr):6.2f} test={ev(score(Vte,m,s,a,use,mode), yte):6.2f}")
        print(f"   equal weights views=(0,1) test={ev(score(Vte,m,s,torch.full_like(a,0.5),(0,1),'a'), yte):6.2f}"
              f"  (0,1,2) test={ev(score(Vte,m,s,torch.full_like(a,0.5),(0,1,2),'a'), yte):6.2f}")
