"""Bootstrap final + CLS ensemble (B16 local, L14, EVA02-L14) vs upstream PIAA; cfgs from results/final_cls_ens.json."""
import json, os, sys, numpy as np, torch, torch.nn.functional as F
from explore.calib import load
from explore.final_cls_ens import ext_cls
from explore.final_eval import summaries
from piaa_ext import aggregate as agg
from piaa_ext.metrics import ap_per_class
sp = lambda x, T: F.softmax(x * T, -1)
J = json.load(open("results/final_cls_ens.json"))
torch.manual_seed(0); out = {}
for ds in sys.argv[1:]:
    S, y = summaries(ds, "test", "1234")
    cL, cE = ext_cls(ds, "test", "L14"), ext_cls(ds, "test", "EVAL14")
    Sb, cb, yb = load(ds, "test"); t = agg.UPSTREAM_TEST_TEMPS[ds]
    base = 0.9 * sp(Sb["pmax"], t["patch"]) + 0.1 * sp(cb, t["cls"])
    def mk(k):
        tx, lt, pa, wb, wl, we, Tp, Tc = k
        return 0.9 * sp(S[("p", tx, float(lt), pa)], Tp) + 0.1 * sp(wb * S[("cls", tx, "g+maxlocal")] + wl * cL + we * cE, Tc)
    N = y.shape[0]; nb = 1000 if N < 10000 else 200; out[ds] = {}
    for name, k in (("own-train", J["rows"][ds]["own"]), ("joint", J["joint"])):
        s = mk(k); d = []
        for _ in range(nb):
            i = torch.randint(0, N, (N,), device="cuda")
            d.append(float(ap_per_class(s[i], y[i]).nanmean() - ap_per_class(base[i], y[i]).nanmean()))
        d = np.array(d); m = float(ap_per_class(s, y).nanmean()); mb = float(ap_per_class(base, y).nanmean())
        out[ds][name] = dict(cfg=k, mAP=m, base=mb, lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
        print(f"{ds:6s} {name:9s} mAP={m:.2f} vs upstream {mb:.2f}: delta={m-mb:+.2f} [{np.percentile(d,2.5):+.2f},{np.percentile(d,97.5):+.2f}]", flush=True)
json.dump(out, open("results/bootstrap_clsens.json", "w"), indent=1)
