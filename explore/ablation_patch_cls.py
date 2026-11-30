"""Ablation for the report: patch branch {single-scale view0, multi-scale} x CLS branch
{B/16 global, B/16 g+maxlocal, +L/14, EVA02-L only, 3-way ensemble}. Temps (and text/learnT) chosen on train.
  python -m explore.ablation_patch_cls voc07 coco nus"""
import itertools, json, sys, torch, torch.nn.functional as F
from explore.final_cls_ens import ext_cls
from explore.final_eval import summaries
from piaa_ext.metrics import ap_per_class
from piaa_ext.multiscale_final import LTS, TEXTS
sp = lambda x, T: F.softmax(x * T, -1)
TPS, TCS = (50, 100, 200, 400, 800), (10, 20, 40, 80)
CLS = {"B16 global": lambda S, t, L, E: S[("cls", t, "global")],
       "B16 g+local": lambda S, t, L, E: S[("cls", t, "g+maxlocal")],
       "B16 local + L14": lambda S, t, L, E: 0.5 * S[("cls", t, "g+maxlocal")] + 0.5 * L,
       "EVA02-L only": lambda S, t, L, E: E,
       "3-way (.25/.25/.5)": lambda S, t, L, E: 0.25 * S[("cls", t, "g+maxlocal")] + 0.25 * L + 0.5 * E}
out = {}
for ds in sys.argv[1:]:
    R = {}
    for s in ("train", "test"):
        S, y = summaries(ds, s, "1234")
        L, E = ext_cls(ds, s, "L14"), ext_cls(ds, s, "EVAL14")
        for (cn, cf), t, lt, pa in itertools.product(CLS.items(), TEXTS, LTS, ("view0", "ms")):
            pas = ("view0",) if pa == "view0" else ("mean_g", "max_all")
            c = cf(S, t, L, E)
            for p_ in pas:
                p = S[("p", t, lt, p_)]
                for Tp, Tc in itertools.product(TPS, TCS):
                    R[(s, cn, pa, t, lt, p_, Tp, Tc)] = float(ap_per_class(0.9 * sp(p, Tp) + 0.1 * sp(c, Tc), y).nanmean())
        del S
    print(f"\n{ds}: rows = CLS branch, cols = patch branch (test mAP, cfg chosen on train)")
    out[ds] = {}
    for cn in CLS:
        line = f"  {cn:20s}"
        for pa in ("view0", "ms"):
            ks = [k[1:] for k in R if k[0] == "train" and k[1] == cn and k[2] == pa]
            kb = max(ks, key=lambda k: R[("train",) + k])
            out[ds][f"{cn}|{pa}"] = R[("test",) + kb]
            line += f"  {('single-scale' if pa == 'view0' else 'multi-scale')}={R[('test',) + kb]:6.2f}"
        print(line, flush=True)
json.dump(out, open("results/ablation_patch_cls.json", "w"), indent=1)
