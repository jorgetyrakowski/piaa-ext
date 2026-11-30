"""A2b: keep SC-CLIP features, propagate them with DINOv2 patch affinities: f' = norm((1-lam) f + lam * A f),
A = softmax(gamma*(S - beta*mean(S))) restricted to S>beta*mean (ProxyCLIP form). Writes cache/scclip_dino<lam>/.
  python -m explore.dino_refine voc07 0.3 0.5 1.0"""
import os, sys, numpy as np, torch, torch.nn.functional as F
from piaa_ext.extract import CACHE
ds, lams = sys.argv[1], [float(x) for x in sys.argv[2:]]
for split in ("train", "test"):
    f = np.load(f"{CACHE}/scclip/{ds}_{split}.npy", mmap_mode="r")
    d = np.load(f"{CACHE}/dino/{ds}_{split}.npy", mmap_mode="r")
    outs = {}
    for lam in lams:
        p = f"{CACHE}/scclip_dino{lam:g}/{ds}_{split}.npy"
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            outs[lam] = np.lib.format.open_memmap(p, mode="w+", dtype=np.float16, shape=f.shape)
    for s in range(0, f.shape[0], 512):
        x = torch.from_numpy(np.ascontiguousarray(f[s:s + 512])).cuda().float()
        g = torch.from_numpy(np.ascontiguousarray(d[s:s + 512])).cuda().float()
        S = g @ g.transpose(1, 2)
        S = (S - S.mean(dim=(1, 2), keepdim=True) * 1.2) * 3.0
        S[S < 0] = float("-inf")
        A = torch.nan_to_num(torch.softmax(S, -1), nan=0.0)
        Ax = A @ x
        for lam, o in outs.items():
            o[s:s + 512] = F.normalize((1 - lam) * x + lam * Ax, dim=-1).cpu().numpy().astype(np.float16)
    for o in outs.values():
        o.flush()
    print(ds, split, "done", flush=True)
