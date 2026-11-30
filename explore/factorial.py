"""Factorial ablation from cached grids: scale (patch view0 vs multi-scale) x local-CLS x prompts x learnT.
Temps (Tp,Tc) re-selected on train for every cell; report test."""
import itertools, sys
from explore.final_joint import get_grid
for ds in sys.argv[1:]:
    tr, te = get_grid(ds, "train"), get_grid(ds, "test")
    print(f"\n{ds}: (temps chosen on train per cell)  test mAP")
    print(f"{'patch':8s} {'cls':10s} {'text':6s} {'learnT':6s}  test")
    rows = []
    for pa, ca, t, lt in itertools.product(("view0", "ms-best"), ("global", "g+maxlocal"), ("single", "scene"), (100.0, 0.1)):
        pas = ("mean_g", "max_all") if pa == "ms-best" else ("view0",)
        cands = [k for k in tr if k[2] in pas and k[3] == ca and k[0] == t and k[1] == lt]
        k = max(cands, key=tr.get)
        rows.append((pa, ca, t, lt, te[k], k))
        print(f"{pa:8s} {ca:10s} {t:6s} {lt:<6g}  {te[k]:6.2f}   ({k[2]}, Tp={k[4]}, Tc={k[5]})")
    base = [r for r in rows if r[:4] == ("view0", "global", "single", 100.0)][0][4]
    # marginal effect of each factor = mean over the other factors of (on - off), using train-selected learnT
    def eff(i, on, off):
        d = [a[4] - b[4] for a in rows for b in rows if a[i] == on and b[i] == off and all(a[j] == b[j] for j in range(4) if j != i)]
        return sum(d) / len(d)
    print(f"marginal effects (mean over other factors): scale {eff(0,'ms-best','view0'):+.2f} | local CLS {eff(1,'g+maxlocal','global'):+.2f} | "
          f"scene prompts {eff(2,'scene','single'):+.2f} | learnT 0.1 vs 100 {eff(3,0.1,100.0):+.2f}   (base single-scale = {base:.2f})")
