"""Final pipeline + L/14 global [CLS] averaged into the CLS branch: c = v*c_B16(agg) + (1-v)*c_L14.
Grid extends explore/final_eval.grid with v in {1, 0.5}; per-dataset own-train cfg + joint cfg over given datasets."""
import itertools, json, os, sys, numpy as np, torch, torch.nn.functional as F
from explore.final_eval import summaries
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.multiscale_final import LTS, TEXTS
sp = lambda x, T: F.softmax(x * T, -1)
TPS, TCS = (50, 100, 200, 400, 800), (10, 20, 40, 80)
G = {}
for ds in sys.argv[1:]:
    tl = torch.load(os.path.join(CACHE, "text", f"{ds}_L14.pt")).cuda().float()
    for s in ("train", "test"):
        p = f"results/grids/l14cls_{ds}_{s}.json"
        if os.path.exists(p):
            G[(ds, s)] = {tuple(json.loads(k)): v for k, v in json.load(open(p)).items()}; continue
        S, y = summaries(ds, s, "1234")
        from piaa_ext.run import load_valid
        cL = torch.from_numpy(np.load(os.path.join(CACHE, "cls_L14", f"{ds}_{s}.npy"))).cuda().float() @ tl.T
        vv = load_valid(f"{ds}_{s}")
        if vv is not None and not vv.all():
            cL = cL[torch.from_numpy(vv).cuda()]
        R = {}
        for t, lt, pa, ca, v in itertools.product(TEXTS, LTS, ("mean_g", "max_all"), ("global", "g+maxlocal"), (1.0, 0.5)):
            pB, c = S[("p", t, lt, pa)], v * S[("cls", t, ca)] + (1 - v) * cL
            for Tp, Tc in itertools.product(TPS, TCS):
                R[(t, lt, pa, ca, v, Tp, Tc)] = float(ap_per_class(0.9 * sp(pB, Tp) + 0.1 * sp(c, Tc), y).nanmean())
        G[(ds, s)] = R
        json.dump({json.dumps(list(k)): v for k, v in R.items()}, open(p, "w"))
        del S
dss = sys.argv[1:]
keys = set.intersection(*[set(G[(d, "train")]) for d in dss])
best = {d: max(G[(d, "train")].values()) for d in dss}
joint = max(keys, key=lambda k: np.mean([G[(d, "train")][k] - best[d] for d in dss]))
print("JOINT cfg:", joint)
out = {}
for d in dss:
    own = max(G[(d, "train")], key=G[(d, "train")].get)
    out[d] = dict(own=list(own), own_test=G[(d, "test")][own], joint_test=G[(d, "test")][joint])
    print(f"{d:6s} own-train test={G[(d,'test')][own]:.2f} cfg={own} | joint test={G[(d,'test')][joint]:.2f}")
json.dump(dict(joint=list(joint), rows=out), open("results/final_l14cls.json", "w"), indent=1)
