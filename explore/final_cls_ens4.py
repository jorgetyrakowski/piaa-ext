"""Final multi-scale pipeline with a 4-way CLS ensemble: c = wB*c_B16(g+maxlocal) + wL*c_L14 + wE*c_EVA02L14 + wS*c_SigLIP2.
Per-dataset own-train cfg + joint cfg over given datasets; grids cached in results/grids/clsens_*.json."""
import itertools, json, os, sys, numpy as np, torch, torch.nn.functional as F
from explore.final_eval import summaries
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.multiscale_final import LTS, TEXTS
from piaa_ext.run import load_valid
sp = lambda x, T: F.softmax(x * T, -1)
TPS, TCS = (50, 100, 200, 400, 800), (10, 20, 40, 80)
WS = ((0.25, 0.25, 0.5, 0), (0, 0, 0.5, 0.5), (0.25, 0.25, 0.25, 0.25), (0.2, 0.2, 0.3, 0.3), (0, 0, 0, 1), (0.25, 0, 0.25, 0.5))
def ext_cls(ds, s, tag):
    t = torch.load(os.path.join(CACHE, "text", f"{ds}_{tag}.pt")).cuda().float()
    c = torch.from_numpy(np.load(os.path.join(CACHE, f"cls_{tag}", f"{ds}_{s}.npy"))).cuda().float() @ t.T
    v = load_valid(f"{ds}_{s}")
    return c[torch.from_numpy(v).cuda()] if v is not None and not v.all() else c
def main():
    G = {}
    for ds in sys.argv[1:]:
        for s in ("train", "test"):
            p = f"results/grids/clsens4_{ds}_{s}.json"
            if os.path.exists(p):
                G[(ds, s)] = {tuple(json.loads(k)): v for k, v in json.load(open(p)).items()}; continue
            S, y = summaries(ds, s, "1234")
            cL, cE, cS = ext_cls(ds, s, "L14"), ext_cls(ds, s, "EVAL14"), ext_cls(ds, s, "SIGLIP2")
            R = {}
            for t, lt, pa, w in itertools.product(TEXTS, LTS, ("mean_g", "max_all"), WS):
                pB = S[("p", t, lt, pa)]
                c = w[0] * S[("cls", t, "g+maxlocal")] + w[1] * cL + w[2] * cE + w[3] * cS
                for Tp, Tc in itertools.product(TPS, TCS):
                    R[(t, lt, pa) + tuple(w) + (Tp, Tc)] = float(ap_per_class(0.9 * sp(pB, Tp) + 0.1 * sp(c, Tc), y).nanmean())
            G[(ds, s)] = R
            json.dump({json.dumps(list(k)): v for k, v in R.items()}, open(p, "w"))
            del S
            print(f"[{ds} {s}] grid done", flush=True)
    dss = sys.argv[1:]
    keys = set.intersection(*[set(G[(d, "train")]) for d in dss])
    best = {d: max(G[(d, "train")].values()) for d in dss}
    joint = max(keys, key=lambda k: np.mean([G[(d, "train")][k] - best[d] for d in dss]))
    print("JOINT cfg:", joint)
    out = {}
    for d in dss:
        own = max(G[(d, "train")], key=G[(d, "train")].get)
        eva_only = max((k for k in G[(d, "train")] if k[3:7] == (0, 0, 0, 1)), key=G[(d, "train")].get)
        out[d] = dict(own=list(own), own_test=G[(d, "test")][own], joint_test=G[(d, "test")][joint])
        print(f"{d:6s} own-train test={G[(d,'test')][own]:.2f} cfg={own} | joint test={G[(d,'test')][joint]:.2f} | CLS=SigLIP2 only test={G[(d,'test')][eva_only]:.2f}")
    json.dump(dict(joint=list(joint), rows=out), open("results/final_cls_ens4.json", "w"), indent=1)


if __name__ == '__main__':
    main()
