"""Third view: SC-CLIP patch-text cosine, max over patches (the zero-shot segmentation score)."""
import os, sys, numpy as np, torch, torch.nn.functional as F
from piaa_ext.extract import CACHE
from piaa_ext.run import load_feats
for ds in sys.argv[1:]:
    text = F.normalize(torch.load(os.path.join(CACHE, "text", f"{ds}.pt")).cuda().float(), dim=-1)
    for sp in ("train", "test"):
        out = os.path.join(CACHE, "summ", "scclip", f"{ds}_{sp}_ptext.pt")
        if os.path.exists(out): continue
        f = load_feats("scclip", f"{ds}_{sp}"); r = []
        for s in range(0, f.shape[0], 1024):
            x = F.normalize(torch.from_numpy(np.ascontiguousarray(f[s:s+1024])).cuda().float(), dim=-1)
            sim = x @ text.T
            r.append(torch.stack([sim.amax(1), sim.mean(1)], -1).cpu())
        torch.save(torch.cat(r), out); print(ds, sp, flush=True)
