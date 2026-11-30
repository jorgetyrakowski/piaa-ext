"""Bootstrap the SigLIP2-CLS final (train-selected per dataset, results/cls_siglip.json) vs upstream PIAA."""
import ast, json, sys, numpy as np, torch, torch.nn.functional as F
from explore.calib import load
from explore.final_cls_ens import ext_cls
from explore.final_eval import summaries
from piaa_ext import aggregate as agg
from piaa_ext.metrics import ap_per_class
sp = lambda x, T: F.softmax(x * T, -1)
J, Jp = json.load(open("results/cls_siglip.json")), json.load(open("results/final_cls_ens.json"))
torch.manual_seed(0); out = {}
for ds in sys.argv[1:]:
    w, Tp, Tc = ast.literal_eval(J[ds]["best"]["cfg"])
    tx, lt, pa = Jp["rows"][ds]["own"][:3]
    S, y = summaries(ds, "test", "1234")
    c = w[0] * S[("cls", tx, "g+maxlocal")] + w[1] * ext_cls(ds, "test", "L14") + w[2] * ext_cls(ds, "test", "EVAL14") + w[3] * ext_cls(ds, "test", "SIGLIP2")
    s = 0.9 * sp(S[("p", tx, float(lt), pa)], Tp) + 0.1 * sp(c, Tc)
    Sb, cb, _ = load(ds, "test"); t = agg.UPSTREAM_TEST_TEMPS[ds]
    base = 0.9 * sp(Sb["pmax"], t["patch"]) + 0.1 * sp(cb, t["cls"])
    N = y.shape[0]; nb = 1000 if N < 10000 else 200; d = []
    for _ in range(nb):
        i = torch.randint(0, N, (N,), device="cuda")
        d.append(float(ap_per_class(s[i], y[i]).nanmean() - ap_per_class(base[i], y[i]).nanmean()))
    d = np.array(d); m, mb = float(ap_per_class(s, y).nanmean()), float(ap_per_class(base, y).nanmean())
    out[ds] = dict(mAP=m, base=mb, lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), cfg=[tx, lt, pa, list(w), Tp, Tc])
    print(f"{ds:6s} mAP={m:.2f} vs upstream {mb:.2f}: delta={m-mb:+.2f} [{np.percentile(d,2.5):+.2f},{np.percentile(d,97.5):+.2f}]", flush=True)
json.dump(out, open("results/bootstrap_siglip.json", "w"), indent=1)
