"""Cardinality-aware temperature: per image, pick T so that perplexity(softmax(T*s)) = target k."""
import os, sys, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from piaa_ext.exp_agg import patch_summaries
from piaa_ext.run import get_classifier, get_maps, cls_logits, UPSTREAM_LEARN_TEMP
from piaa_ext.datasets import label_matrix
from piaa_ext.metrics import ap_per_class
import numpy as np

def temp_for_perplexity(s, k, iters=40, lo=-2.0, hi=6.0):
    """s [N,C], k [N] target perplexity (>=1). Bisection on log10 T (perplexity decreases with T)."""
    a = torch.full((s.shape[0],), lo); b = torch.full((s.shape[0],), hi)
    sc = s - s.mean(1, keepdim=True)
    for _ in range(iters):
        mid = (a + b) / 2
        p = F.softmax(sc * (10 ** mid).unsqueeze(1), -1)
        ppl = torch.exp(-(p * p.clamp_min(1e-12).log()).sum(1))
        too_flat = ppl > k  # need higher T
        a = torch.where(too_flat, mid, a); b = torch.where(too_flat, b, mid)
    return 10 ** ((a + b) / 2)

def card_estimate(frac, maxp, thr):
    """label-free: number of classes that win at least `thr` share of the patches."""
    return (frac >= thr).sum(1).clamp_min(1).float()

ds = sys.argv[1]; tag = "scclip"
lt = UPSTREAM_LEARN_TEMP[ds]; clf = get_classifier(ds, tag, 512, lt); nm = f"K512_T{lt:g}"
D = {}
for sp in ("train", "test"):
    S = patch_summaries(get_maps(ds, tag, f"{ds}_{sp}", nm, clf["W"], clf["b"]), ks=(1,))
    D[sp] = (S["max"], cls_logits(ds, f"{ds}_{sp}").cpu(), label_matrix(f"{ds}_{sp}"), S["frac"])
m = lambda s, y: float(ap_per_class(s, y).nanmean())
p, c, y, frac = D["test"]
kt = y.sum(1).float().clamp_min(1)
print(f"[{ds}] true cardinality mean={kt.mean():.2f}")
for thr in (0.02, 0.05, 0.1):
    ke = card_estimate(frac, p, thr)
    print(f"  est(thr={thr}) mean={ke.mean():.2f} corr={np.corrcoef(ke.numpy(), kt.numpy())[0,1]:.3f}")
def fuse(kp, kc, rho_p, rho_c, a=0.9):
    Tp = temp_for_perplexity(p, (kp * rho_p).clamp_min(1)); Tc = temp_for_perplexity(c, (kc * rho_c).clamp_min(1))
    return a * F.softmax((p - p.mean(1, keepdim=True)) * Tp[:, None], -1) + (1 - a) * F.softmax((c - c.mean(1, keepdim=True)) * Tc[:, None], -1)
print("ORACLE per-image k (true cardinality):")
for rp in (1, 2, 4):
    for rc in (1, 2, 4):
        print(f"  rho_p={rp} rho_c={rc}: {m(fuse(kt, kt, rp, rc), y):.2f}")
for thr in (0.02, 0.05):
    ke = card_estimate(frac, p, thr)
    print(f"ESTIMATED per-image k (thr={thr}):")
    for rp in (1, 2, 4):
        for rc in (1, 2, 4):
            print(f"  rho_p={rp} rho_c={rc}: {m(fuse(ke, ke, rp, rc), y):.2f}")
    kd = torch.full_like(ke, ke.mean())
    print(f"  dataset-level k={ke.mean():.2f}:", *[f"(rp={rp},rc={rc}) {m(fuse(kd, kd, rp, rc), y):.2f}" for rp, rc in ((1,1),(2,2),(2,4),(4,4))])
