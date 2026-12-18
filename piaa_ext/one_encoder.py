"""Main method without similar images: A (bank, [CLS] head) + B (context subtraction, evidence scaling) + C (class
descriptions and prompts). Only ViT-B/16 is used. Leave-one-out of this method, same data, search and protocol as
no_siglip_scoring, whose caches it reads. "abc1" is the same configuration as abc_noxi there.

  python -m piaa_ext.one_encoder voc07 voc12 coco nus    -> results/one_encoder.json
"""
import json
import os
import sys

import torch

from . import evaluate as ev
from . import no_siglip_scoring as N
from .config import RESULTS
from .metrics import mAP

M = {"text", "bank", "head", "es"}
OUT = os.path.join(RESULTS, "one_encoder.json")
STEPS = {"abc1": (M, N.ALLB), "no_A": (M - {"bank", "head"}, N.ALLB), "no_B": (M - {"es"}, N.NOCS),
         "no_C": (M - {"text"}, N.ALLB), "no_bank": (M - {"bank"}, N.ALLB), "no_head": (M - {"head"}, N.ALLB),
         "no_cs": (M, N.NOCS), "no_es": (M - {"es"}, N.ALLB)}


@torch.no_grad()
def run(ds):
    N.single_scale(ds), N.siglip2(ds), N.view0(ds)  # cached
    D = N.Data(ds)
    y, ytr = D.Y["test"], D.Y["train"]
    nb = 1000 if y.shape[0] < 10000 else 200
    b0c = {a: v[0] for a, v in ev.axis_options(D, set()).items()}
    ev.SV_NAMES = ("cached",)
    Z0, _, _ = ev.Search(D).run(set(), b0c)
    res = {"B0": dict(test=mAP(Z0["test"], y))}
    for name, (unl, banks) in STEPS.items():
        Z, cfg, _ = N.search(D, unl, b0c, banks)
        t = mAP(Z["test"], y)
        lo, hi = ev.boot(Z["test"], Z0["test"], y, nb)
        r = res[name] = dict(train=mAP(Z["train"], ytr), test=t, d_b0=t - res["B0"]["test"], lo_b0=lo, hi_b0=hi,
                             cfg={k: str(v) for k, v in cfg.items()})
        if name == "abc1":
            Zm = Z["test"]
        else:
            r["d_main"] = t - res["abc1"]["test"]
            r["lo_main"], r["hi_main"] = ev.boot(Z["test"], Zm, y, nb)
        print(ds, name, f"{t:.2f} vs B0 {r['d_b0']:+.2f} [{lo:+.2f},{hi:+.2f}]",
              f"vs main {r['d_main']:+.2f} [{r['lo_main']:+.2f},{r['hi_main']:+.2f}]" if "d_main" in r else "", cfg, flush=True)
    return res


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        r = run(ds)
        a = json.load(open(OUT)) if os.path.exists(OUT) else {}
        a[ds] = r
        json.dump(a, open(OUT, "w"), indent=1)
        torch.cuda.empty_cache()
