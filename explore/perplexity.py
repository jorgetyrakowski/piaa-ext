"""Do the optimal (Tc,Tp) per dataset correspond to a common, label-free target (softmax perplexity)?"""
import sys, torch, torch.nn.functional as F
from explore.calib import load
from piaa_ext.metrics import ap_per_class

def ppl(x, T):
    p = F.softmax(x * T, 1); return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum(1)).mean())

for ds in sys.argv[1:]:
    S, c, y = load(ds, "train"); p = S["pmax"]
    card = float(y.float().sum(1).mean())
    Tcs, Tps = [5, 10, 20, 40, 80, 160], [50, 100, 200, 400, 800, 1600, 3200]
    print(f"\n{ds}: C={y.shape[1]} mean labels/img (train)={card:.2f}")
    print("perplexity CLS :", {T: round(ppl(c, T), 2) for T in Tcs})
    print("perplexity PAT :", {T: round(ppl(p, T), 2) for T in Tps})
    best = []
    print("train mAP  rows=Tc cols=Tp", Tps)
    for Tc in Tcs:
        row = []
        for Tp in Tps:
            m = float(ap_per_class(0.9 * F.softmax(p * Tp, 1) + 0.1 * F.softmax(c * Tc, 1), y).nanmean())
            row.append(m); best.append((m, Tc, Tp))
        print(f"Tc={Tc:4d} " + " ".join(f"{m:6.2f}" for m in row))
    best.sort(reverse=True); print("top3:", best[:3])
