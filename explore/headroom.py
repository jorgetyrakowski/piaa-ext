"""How much can ANY per-class fusion of the two branches gain? Supervised per-class logistic regression
on train labels with a rich feature set (upper bound for label-free adaptive aggregation)."""
import sys, torch, torch.nn.functional as F
from explore.calib import load, logreg_upper, center, stdz, lsm
from piaa_ext import aggregate as agg
from piaa_ext.metrics import ap_per_class

def fe(S, c):
    p = S["pmax"]
    f = [p, c, center(p), center(c), stdz(p), stdz(c), S["ptop4"], S["pmean"], S["lmax"], S["frac"]]
    f += [lsm(p, T) for T in (200, 400, 800, 1600)] + [lsm(c, T) for T in (10, 20, 40, 80)]
    return torch.stack(f, -1)

for ds in sys.argv[1:]:
    Str, ctr, ytr = load(ds, "train"); Ste, cte, yte = load(ds, "test")
    t = agg.UPSTREAM_TEST_TEMPS[ds]
    u = float(ap_per_class(0.9 * F.softmax(Ste["pmax"] * t["patch"], 1) + 0.1 * F.softmax(cte * t["cls"], 1), yte).nanmean())
    s = logreg_upper(fe(Str, ctr), ytr, fe(Ste, cte))
    print(f"{ds}: upstream(tuned)={u:.2f}  supervised per-class fusion, 18 feats={float(ap_per_class(s, yte).nanmean()):.2f}", flush=True)
