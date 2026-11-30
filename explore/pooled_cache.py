"""Cache single-scale pooled patch scores (max_p softmax(GDA/500)) for several Stage-II learn temperatures.
  python -m explore.pooled_cache voc07 100 0.1 0.01   -> cache/pooled/<ds>_<split>_T<lt>.pt"""
import os, sys, torch
from explore.prompts import pooled_gda
from piaa_ext.extract import CACHE
from piaa_ext.pvcl import finish_pvcl, stage1_bank
from piaa_ext.run import load_feats, load_valid
ds = sys.argv[1]
text = torch.load(f"{CACHE}/text/{ds}.pt").cuda().float()
ftr = load_feats("scclip", f"{ds}_train")
vecs, probs = stage1_bank(ftr, text, 512, valid=load_valid(f"{ds}_train"))
os.makedirs(f"{CACHE}/pooled", exist_ok=True)
for T in [float(t) for t in sys.argv[2:]]:
    W, b, info = finish_pvcl(vecs, probs, text, T, return_info=True)
    for split in ("train", "test"):
        out = f"{CACHE}/pooled/{ds}_{split}_T{T:g}.pt"
        if not os.path.exists(out):
            torch.save(dict(pmax=pooled_gda(load_feats("scclip", f"{ds}_{split}"), W, b).half().cpu(), W=W.cpu(), b=b.cpu(),
                            kept=info["stage3"] / info["stage1"]), out)
    print(ds, T, "kept", round(info["stage3"] / info["stage1"], 3), flush=True)
