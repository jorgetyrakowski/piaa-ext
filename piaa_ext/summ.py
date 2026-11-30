"""Compact per-(image,class) summaries of the GDA maps, cached: avoids re-reading the [N,196,C] maps."""
import os

import numpy as np
import torch
import torch.nn.functional as F

from . import aggregate as agg
from .extract import CACHE
from .run import UPSTREAM_LEARN_TEMP, get_classifier, get_maps, load_valid


@torch.no_grad()
def summaries(ds, split, tag="scclip", K=512, lt=None, chunk=512, dev="cuda"):
    lt = UPSTREAM_LEARN_TEMP[ds] if lt is None else lt
    name = f"K{K}_T{lt:g}"
    path = os.path.join(CACHE, "summ", tag, f"{ds}_{split}_{name}.pt")
    if os.path.exists(path):
        return torch.load(path)
    clf = get_classifier(ds, tag, K, lt)
    maps = get_maps(ds, tag, f"{ds}_{split}", name, clf["W"], clf["b"])
    out = {}
    for s in range(0, maps.shape[0], chunk):
        m = torch.from_numpy(np.ascontiguousarray(maps[s:s + chunk])).to(dev).float()
        p = F.softmax(m / agg.GDA_TEMP, dim=-1)
        r = dict(pmax=p.amax(1), pmean=p.mean(1), ptop4=p.topk(4, dim=1).values.mean(1),
                 lmax=m.amax(1) / agg.GDA_TEMP, frac=F.one_hot(m.argmax(-1), m.shape[-1]).float().mean(1))
        for k, v in r.items():
            out.setdefault(k, []).append(v.cpu())
    out = {k: torch.cat(v) for k, v in out.items()}
    v = load_valid(f"{ds}_{split}")
    out["valid"] = None if v is None else torch.from_numpy(v).bool()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(out, path)
    return out
