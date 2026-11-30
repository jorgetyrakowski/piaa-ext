"""Paired bootstrap: multi-scale (frozen VOC07-train config and per-dataset train-selected config) vs upstream PIAA
(per-dataset hidden temps, batch-fixed features)."""
import json, sys, numpy as np, torch
from explore.ms_select import CLS, PATCH, ev, ms_load, sp
from piaa_ext import aggregate as agg
from piaa_ext.metrics import ap_per_class
R = json.load(open("results/ms_select.json"))
frozen = tuple(R["frozen"])
own = {r["ds"]: tuple(r["own_cfg"]) for r in R["rows"]}
torch.manual_seed(0)
out = {}
for ds in sys.argv[1:]:
    S, c, y, P, L = ms_load(ds, "test")
    t = agg.UPSTREAM_TEST_TEMPS[ds]
    base = 0.9 * sp(S["pmax"], t["patch"]) + 0.1 * sp(c, t["cls"])
    mk = lambda k: 0.9 * sp(PATCH[k[0]](S, P), k[2]) + 0.1 * sp(CLS[k[1]](c, L), k[3])
    sc = {"frozen": mk(frozen), "own-train": mk(own[ds])}
    nb = 1000 if y.shape[0] < 10000 else 200
    N = y.shape[0]; yc = y.cuda()
    res = {}
    for name, s in sc.items():
        d = []
        for _ in range(nb):
            i = torch.randint(0, N, (N,), device="cuda")
            d.append(float(ap_per_class(s[i], yc[i]).nanmean() - ap_per_class(base[i], yc[i]).nanmean()))
        d = np.array(d); delta = ev(s, yc) - ev(base, yc)
        res[name] = dict(delta=delta, lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), p_le0=float((d <= 0).mean()), nb=nb)
        print(f"{ds:6s} {name:9s} delta={delta:+.2f} 95%CI=[{res[name]['lo']:+.2f},{res[name]['hi']:+.2f}] P(<=0)={res[name]['p_le0']:.3f} (B={nb})", flush=True)
    out[ds] = res
json.dump(out, open("results/bootstrap_ms.json", "w"), indent=1)
