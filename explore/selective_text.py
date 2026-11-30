"""Selective softmax with a SEMANTIC compatibility graph from CLIP text embeddings (label-free, no LLM)."""
import os, sys, torch, torch.nn.functional as F
from explore.calib import load
from explore.selective import sel_softmax
from piaa_ext.datasets import classes_of
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
ev = lambda x, y: float(ap_per_class(x, y).nanmean())
for ds in sys.argv[1:]:
    Ste, cte, yte = load(ds, "test"); Str, ctr, ytr = load(ds, "train")
    t = F.normalize(torch.load(os.path.join(CACHE, "text", f"{ds}.pt")).cuda().float(), dim=-1)
    sim = t @ t.T; sim.fill_diagonal_(-1); C = sim.shape[0]
    names = classes_of(ds)
    nn = sim.topk(3, 1).indices
    print(f"\n{ds} examples:", {names[i]: [names[j] for j in nn[i].tolist()] for i in range(0, C, max(1, C // 8))})
    full = torch.ones(C, C, device="cuda") - torch.eye(C, device="cuda")
    for r in (0, 1, 2, 3, 5, 8):
        M = full.clone()
        if r:
            idx = sim.topk(r, 1).indices
            M.scatter_(1, idx, 0); M = torch.minimum(M, M.T)  # symmetric: compatible if either is top-r of the other
        Mt = M.T.contiguous()  # sel_softmax expects M[k,c]
        f = lambda S, c, Mp, Mc: 0.9 * sel_softmax(S["pmax"], 200, Mp) + 0.1 * sel_softmax(c, 80, Mc)
        print(f"  r={r}: both train={ev(f(Str,ctr,Mt,Mt), ytr):6.2f} test={ev(f(Ste,cte,Mt,Mt), yte):6.2f} | cls-only test={ev(f(Ste,cte,full,Mt), yte):6.2f} | patch-only test={ev(f(Ste,cte,Mt,full), yte):6.2f}")
