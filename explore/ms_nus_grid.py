import sys, torch
from explore.ms_select import SC, ev, ms_load, sp
ds = sys.argv[1]; split = sys.argv[2]
S, c, y, P, L = ms_load(ds, split)
cl = (L[:, 0] + L[:, 1:].amax(1)) / 2
pm = torch.stack([P[:, s].amax(1) for s in SC.values()]).mean(0)
print("sigma_p (mean cross-class std) ms:", float(pm.std(1).mean()), " single:", float(S["pmax"].std(1).mean()), " sigma_c:", float(cl.std(1).mean()))
print("patch-only ms:", round(ev(pm, y), 2), " cls-local only:", round(ev(cl, y), 2))
for Tc in (10, 20, 40, 80):
    print(f"Tc={Tc:3d} " + " ".join(f"Tp={Tp}:{ev(0.9*sp(pm,Tp)+0.1*sp(cl,Tc), y):6.2f}" for Tp in (100, 400, 1600, 6400)))
