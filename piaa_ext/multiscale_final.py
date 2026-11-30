"""Final combination: ONE backbone pass over multi-scale crops, several PVCL classifiers and text sets at once.

Classifiers: text set in {single, scene} x Stage-II learn T in {authors/off=100, 0.1}; learned (single-scale bank)
and cached on first use. Outputs are disk memmaps (RAM safe):
  cache/msf/<ds>_<split>_g<grids>/pmax_<text>_T<lt>.npy  [N,V,C] fp16
  cache/msf/<ds>_<split>_g<grids>/cls_<text>.npy         [N,V,C] fp16

  PIAA_GRIDS=1,2,3,4 python -m piaa_ext.multiscale_final --dataset voc07 --splits train test
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import aggregate as agg
from .backbones import clip as vclip
from .datasets import ImageList
from .extract import CACHE, load_backbone, patch_features
from .multiscale import GRIDS, NV, PRE, grid_crops
from .pvcl import learn_pvcl
from .run import load_feats, load_valid

BB = os.environ.get("PIAA_BACKBONE", "scclip")  # dense front-end: scclip / sclip / itaclip
BSUF = "" if BB == "scclip" else f"_{BB}"
TEXTS = ("single", "scene")
LTS = (100.0, 0.1)


def classifier(ds, text_name, lt, text):
    path = os.path.join(CACHE, "clf", BB, f"{ds}_K512_T{lt:g}_txt{text_name}.pt")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        W, b = learn_pvcl(load_feats(BB, f"{ds}_train"), text, K=512, temperature=lt, valid=load_valid(f"{ds}_train"))
        torch.save(dict(W=W.cpu(), b=b.cpu()), path)
    return torch.load(path)


def text_set(ds, name):
    # explore/prompts.py caches these: <ds>_single.pt / <ds>_scene.pt
    p = os.path.join(CACHE, "text", f"{ds}_{name}.pt")
    if not os.path.exists(p):
        from explore.prompts import SETS, text_emb
        from .datasets import classes_of
        m = vclip.load("ViT-B/16", device="cuda")[0].eval()
        torch.save(text_emb(m, classes_of(ds), SETS[name]).cpu(), p)
    return torch.load(p).cuda().float()


@torch.no_grad()
def run(ds, splits, bs=24, workers=6, device="cuda"):
    texts = {t: text_set(ds, t) for t in TEXTS}
    clfs = {}
    for t in TEXTS:
        for lt in LTS:
            c = classifier(ds, t, lt, texts[t])
            clfs[f"{t}_T{lt:g}"] = (c["W"].to(device).half(), c["b"].to(device).half())
    pmodel = load_backbone(BB, device, batch_fix=True)
    vmodel = vclip.load("ViT-B/16", device=device)[0].eval()
    C = next(iter(texts.values())).shape[0]
    g = "".join(map(str, GRIDS))
    for split in splits:
        d = os.path.join(CACHE, "msf", f"{ds}_{split}_g{g}{BSUF}")
        if os.path.exists(os.path.join(d, "DONE")):
            print("[skip]", d)
            continue
        os.makedirs(d, exist_ok=True)
        dset = ImageList(f"{ds}_{split}", PRE)
        N = len(dset)
        mk = lambda n: np.lib.format.open_memmap(os.path.join(d, n + ".npy"), mode="w+", dtype=np.float16, shape=(N, NV, C))  # noqa: E731
        out = {f"pmax_{k}": mk(f"pmax_{k}") for k in clfs}
        out.update({f"cls_{t}": mk(f"cls_{t}") for t in TEXTS})
        dl = DataLoader(dset, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
        t0, i = time.time(), 0
        for x, _ in dl:
            x = x.to(device, non_blocking=True)
            B = x.shape[0]
            v = grid_crops(x)
            f = patch_features(pmodel, BB, v, device).half()
            for k, (W, b) in clfs.items():
                lg = (f @ W + b).float() / agg.GDA_TEMP
                out[f"pmax_{k}"][i:i + B] = F.softmax(lg, -1).amax(1).view(B, NV, C).cpu().numpy()
            cv = F.normalize(vmodel.encode_image(v).float(), dim=-1)
            for t in TEXTS:
                out[f"cls_{t}"][i:i + B] = (cv @ texts[t].T).view(B, NV, C).cpu().numpy()
            i += B
        for a in out.values():
            a.flush()
        del out
        open(os.path.join(d, "DONE"), "w").write(json.dumps(dict(n=N, views=NV, seconds=time.time() - t0)))
        print(json.dumps(dict(split=f"{ds}_{split}", n=N, views=NV, seconds=time.time() - t0)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    a = ap.parse_args()
    run(a.dataset, a.splits)
