"""(1) CLS-only mAP of each backbone; (2) final pipeline with CLS ensembles that include SigLIP2-SO400M.
Patch config (text, learnT, patch-agg) fixed to each dataset's own-train best from results/final_cls_ens.json;
CLS weights + (Tp,Tc) chosen on train."""
import itertools, json, sys, torch, torch.nn.functional as F
from explore.final_cls_ens import ext_cls
from explore.final_eval import summaries
from piaa_ext.metrics import ap_per_class
sp = lambda x, T: F.softmax(x * T, -1)
J = json.load(open("results/final_cls_ens.json"))
W4 = [(0.25, 0.25, 0.5, 0), (0, 0, 0.5, 0.5), (0.25, 0.25, 0.25, 0.25), (0.2, 0.2, 0.3, 0.3), (0, 0, 0, 1), (0.25, 0, 0.25, 0.5), (0, 0, 1, 0)]
out = {}
for ds in sys.argv[1:]:
    own = J["rows"][ds]["own"]; tx, lt, pa = own[0], float(own[1]), own[2]
    R, CO = {}, {}
    for s in ("train", "test"):
        S, y = summaries(ds, s, "1234")
        C = {"B16local": S[("cls", tx, "g+maxlocal")], "L14": ext_cls(ds, s, "L14"), "EVA": ext_cls(ds, s, "EVAL14"), "SigLIP2": ext_cls(ds, s, "SIGLIP2")}
        for k, v in C.items():
            CO[(s, k)] = float(ap_per_class(v, y).nanmean())
        p = S[("p", tx, lt, pa)]
        for w, Tp, Tc in itertools.product(W4, (50, 100, 200, 400, 800), (10, 20, 40, 80)):
            c = w[0] * C["B16local"] + w[1] * C["L14"] + w[2] * C["EVA"] + w[3] * C["SigLIP2"]
            R[(s, w, Tp, Tc)] = float(ap_per_class(0.9 * sp(p, Tp) + 0.1 * sp(c, Tc), y).nanmean())
        del S
    print(f"\n{ds}: CLS-only test mAP (raw cos):", {k: round(CO[('test', k)], 2) for k in ("B16local", "L14", "EVA", "SigLIP2")})
    out[ds] = {}
    for w in W4:
        kk = max(((Tp, Tc) for Tp in (50, 100, 200, 400, 800) for Tc in (10, 20, 40, 80)), key=lambda t: R[("train", w) + t])
        out[ds][str(w)] = R[("test", w) + kk]
        print(f"  w(B16loc,L14,EVA,SigLIP2)={w}: train={R[('train', w) + kk]:.2f} test={R[('test', w) + kk]:.2f} temps={kk}")
    b = max(((w, Tp, Tc) for w in W4 for Tp in (50, 100, 200, 400, 800) for Tc in (10, 20, 40, 80)), key=lambda k: R[("train",) + k])
    print(f"  BEST on train: {b} -> test {R[('test',) + b]:.2f}", flush=True)
    out[ds]["best"] = dict(cfg=str(b), test=R[("test",) + b])
json.dump(out, open("results/cls_siglip.json", "w"), indent=1)
