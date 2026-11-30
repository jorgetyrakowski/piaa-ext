"""N6: label-free per-dataset temperatures for the joint config. Tp = kp / sigma_p(ds), Tc = kc / sigma_c(ds), where
sigma = mean over images of the cross-class std of each branch's score on the UNLABELED train split; (kp, kc) shared
across datasets and chosen on the pooled train splits (min mean regret). Other components = joint config of
results/final_cls_ens4.json (text, learnT, patch agg, CLS weights)."""
import itertools, json, sys, numpy as np, torch, torch.nn.functional as F
from explore.final_cls_ens import ext_cls
from explore.final_eval import summaries
from piaa_ext.metrics import ap_per_class
sp = lambda x, T: F.softmax(x * T, -1)
J = json.load(open("results/final_cls_ens4.json"))
tx, lt, pa, wb, wl, we, ws, _, _ = J["joint"]
KP = (0.03, 0.06, 0.12, 0.25, 0.5, 1); KC = (0.25, 0.5, 1, 2, 4)
R, SIG = {}, {}
for ds in sys.argv[1:]:
    for s in ("train", "test"):
        S, y = summaries(ds, s, "1234")
        p = S[("p", tx, float(lt), pa)]
        c = wb * S[("cls", tx, "g+maxlocal")] + wl * ext_cls(ds, s, "L14") + we * ext_cls(ds, s, "EVAL14") + ws * ext_cls(ds, s, "SIGLIP2")
        if s == "train":
            SIG[ds] = (float(p.std(1).mean()), float(c.std(1).mean()))
        sgp, sgc = SIG[ds]
        for kp, kc in itertools.product(KP, KC):
            R[(ds, s, kp, kc)] = float(ap_per_class(0.9 * sp(p, kp / sgp) + 0.1 * sp(c, kc / sgc), y).nanmean())
        del S
    print(ds, "sigma_p=%.5f sigma_c=%.5f" % SIG[ds], flush=True)
dss = sys.argv[1:]
best = {d: max(R[(d, "train", kp, kc)] for kp, kc in itertools.product(KP, KC)) for d in dss}
k = max(itertools.product(KP, KC), key=lambda k: np.mean([R[(d, "train") + k] - best[d] for d in dss]))
print("shared kappa (kp, kc) =", k)
out = {}
for d in dss:
    own = max(itertools.product(KP, KC), key=lambda kk: R[(d, "train") + kk])
    out[d] = dict(autoT_test=R[(d, "test") + k], Tp=k[0] / SIG[d][0], Tc=k[1] / SIG[d][1], own_kappa_test=R[(d, "test") + own])
    print(f"{d:6s} auto-T joint test={R[(d,'test') + k]:.2f} (Tp={k[0]/SIG[d][0]:.0f}, Tc={k[1]/SIG[d][1]:.0f}) | own-kappa test={R[(d,'test') + own]:.2f}")
json.dump(dict(kappa=list(k), rows=out), open("results/joint_autot.json", "w"), indent=1)
