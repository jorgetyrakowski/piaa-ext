"""I5: final pipeline with a LOCAL SigLIP2 [CLS] ((global + max over the 2x2 crops) / 2 of the text cosines).
Same protocol as explore/cls_siglip.py: patch config fixed to each dataset's own-train best; CLS weights over
(B16local, L14, EVA, SigLIP2-variant) and (Tp, Tc) chosen on train. SigLIP2 variants: cached global, global of the
new pass, local.

  python -m explore.cls_siglip_local voc07 coco
"""
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from explore.final_cls_ens import ext_cls
from explore.final_eval import summaries
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.run import load_valid

sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
J = json.load(open("results/final_cls_ens.json"))
TPS, TCS = (50, 100, 200, 400, 800), (10, 20, 40, 80)
# same CLS-weight grid as explore/cls_siglip.py (not imported: that module runs at import time)
W4 = [(0.25, 0.25, 0.5, 0), (0, 0, 0.5, 0.5), (0.25, 0.25, 0.25, 0.25), (0.2, 0.2, 0.3, 0.3), (0, 0, 0, 1), (0.25, 0, 0.25, 0.5), (0, 0, 1, 0)]


def siglip_views(ds, s, cached):
    t = torch.load(os.path.join(CACHE, "text", f"{ds}_SIGLIP2.pt")).cuda().float()
    V = torch.from_numpy(np.load(os.path.join(CACHE, "cls_SIGLIP2loc", f"{ds}_{s}.npy"))).cuda().float() @ t.T  # [N,5,C]
    v = load_valid(f"{ds}_{s}")
    if v is not None and not v.all():
        V = V[torch.from_numpy(v).cuda()]
    lm = V[:, 1:].amax(1)
    return {"global5": V[:, 0], "local": (V[:, 0] + lm) / 2, "local_c": (cached + lm) / 2,
            "local_c3": (2 * cached + lm) / 3, "local_cg": (cached + V[:, 0] + lm) / 3}


def main(dss):
    out = {}
    for ds in dss:
        own = J["rows"][ds]["own"]; tx, lt, pa = own[0], float(own[1]), own[2]
        R, CO = {}, {}
        for s in ("train", "test"):
            S, y = summaries(ds, s, "1234")
            base = [S[("cls", tx, "g+maxlocal")], ext_cls(ds, s, "L14"), ext_cls(ds, s, "EVAL14")]
            cs = ext_cls(ds, s, "SIGLIP2")
            SV = {"cached": cs, **siglip_views(ds, s, cs)}
            p = S[("p", tx, lt, pa)]
            for name, sv in SV.items():
                CO[(s, name)] = float(ap_per_class(sv, y).nanmean())
                for w, Tp, Tc in itertools.product(W4, TPS, TCS):
                    c = w[0] * base[0] + w[1] * base[1] + w[2] * base[2] + w[3] * sv
                    R[(s, name, w, Tp, Tc)] = float(ap_per_class(0.9 * sp(p, Tp) + 0.1 * sp(c, Tc), y).nanmean())
            del S
        print(f"\n{ds}: SigLIP2 CLS-only test mAP:", {k[1]: round(v, 2) for k, v in CO.items() if k[0] == "test"}, flush=True)
        out[ds] = {"cls_only": {k[1]: v for k, v in CO.items() if k[0] == "test"}}
        for name in ("cached", "global5", "local", "local_c", "local_c3", "local_cg"):
            b = max(itertools.product(W4, TPS, TCS), key=lambda k: R[("train", name) + k])
            out[ds][name] = dict(cfg=str(b), train=R[("train", name) + b], test=R[("test", name) + b])
            print(f"  {name:9s} best on train {b}: train={out[ds][name]['train']:.2f} test={out[ds][name]['test']:.2f}", flush=True)
        json.dump(out, open("results/cls_siglip_local.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
