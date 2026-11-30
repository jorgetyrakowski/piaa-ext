"""N4 summary: for a dense front-end (msf suffix), compare single-scale PIAA-style (view0 patches + global CLS) vs
our multi-scale + local CLS, both with (prompts, learnT, Tp, Tc) chosen on train.
  PIAA_MSF_SUFFIX=_sclip python -m explore.generality_eval voc07 coco"""
import json, os, sys
from explore.final_eval import grid, summaries
out = {}
for ds in sys.argv[1:]:
    G_ = os.environ.get("PIAA_GRIDS_TAG", "123")
    tr, te = (grid(*summaries(ds, s, G_)) for s in ("train", "test"))
    pick = lambda f: max((k for k in tr if f(k)), key=tr.get)
    k_ss = pick(lambda k: k[2] == "view0" and k[3] == "global")
    k_ss_l = pick(lambda k: k[2] == "view0")
    k_ms = pick(lambda k: k[2] != "view0")
    out[ds] = dict(single=te[k_ss], single_localcls=te[k_ss_l], multiscale=te[k_ms], cfg_ms=list(k_ms), cfg_ss=list(k_ss))
    print(f"{ds:6s} single-scale (view0 + global CLS) = {te[k_ss]:.2f} | + local CLS = {te[k_ss_l]:.2f} | multi-scale (14 views) = {te[k_ms]:.2f}  cfg={k_ms}", flush=True)
tag = os.environ.get("PIAA_MSF_SUFFIX", "_scclip").strip("_")
json.dump(out, open(f"results/generality_{tag}.json", "w"), indent=1)
