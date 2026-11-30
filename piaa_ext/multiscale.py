"""Multi-scale grid crops (1x1 + 2x2 + 3x3 = 14 views per image, each resized to 224).

For every crop we keep only compact per-class summaries (the full maps would be ~14x the single-scale cache):
  pmax   [N,14,C]  max over patches of softmax(GDA logits / 500)  (PVCL classifier learned single-scale)
  ptext  [N,14,C]  max over patches of cos(SC-CLIP patch, text)
  cls    [N,14,C]  cos(vanilla CLIP [CLS] of the crop, text)
Crop order: [global, 2x2 row-major (4), 3x3 row-major (9)].

  python -m piaa_ext.multiscale --dataset voc07 --splits test train
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from . import aggregate as agg
from .backbones import clip as vclip
from .datasets import ImageList
from .extract import CACHE, load_backbone, patch_features
from .run import UPSTREAM_LEARN_TEMP, get_classifier

BIG = 672
GRIDS = tuple(int(g) for g in os.environ.get("PIAA_GRIDS", "1,2,3").split(","))
GSUF = "" if GRIDS == (1, 2, 3) else "_g" + "".join(map(str, GRIDS))  # cache-name suffix
PRE = transforms.Compose([
    transforms.Resize(BIG, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(BIG),
    transforms.ToTensor(),
    transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
])


def grid_crops(x):
    """x [B,3,BIG,BIG] -> [B*V,3,224,224] with V = sum g^2."""
    out = []
    for g in GRIDS:
        s = BIG // g
        for i in range(g):
            for j in range(g):
                c = x[:, :, i * s:(i + 1) * s, j * s:(j + 1) * s]
                if s != 224:
                    c = F.interpolate(c, size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
                out.append(c)
    return torch.stack(out, 1).flatten(0, 1)


NV = sum(g * g for g in GRIDS)
GRID = 42  # common grid: lcm-friendly (3x3 crops are native 14x14 cells)


def aligned_merge(x):
    """LoCo Eq. 8. x [B,NV,14,14,C] per-crop maps -> [B,GRID,GRID,C] mean over the crops covering each cell."""
    B, _, h, w, C = x.shape
    acc = x.new_zeros(B, C, GRID, GRID)
    cnt = x.new_zeros(1, 1, GRID, GRID)
    k = 0
    for g in GRIDS:
        s = GRID // g
        for i in range(g):
            for j in range(g):
                m = x[:, k].permute(0, 3, 1, 2)
                if s != h:
                    m = F.interpolate(m, size=(s, s), mode="bilinear", align_corners=False)
                acc[:, :, i * s:(i + 1) * s, j * s:(j + 1) * s] += m
                cnt[:, :, i * s:(i + 1) * s, j * s:(j + 1) * s] += 1
                k += 1
    return (acc / cnt).permute(0, 2, 3, 1)


@torch.no_grad()
def run(ds, splits, bs=24, workers=6, device="cuda", tag="scclip", K=512, aligned=False, clf_suffix=""):
    lt = UPSTREAM_LEARN_TEMP[ds]
    clf = (torch.load(os.path.join(CACHE, "clf", tag, f"{ds}_K{K}_T{lt:g}{clf_suffix}.pt")) if clf_suffix
           else get_classifier(ds, tag, K, lt))
    W, b = clf["W"].to(device).half(), clf["b"].to(device).half()
    text = F.normalize(torch.load(os.path.join(CACHE, "text", f"{ds}.pt")).to(device).float(), dim=-1)
    pmodel = load_backbone("scclip", device, batch_fix=True)
    vmodel = vclip.load("ViT-B/16", device=device)[0].eval()
    C = text.shape[0]
    for split in splits:
        sp = f"{ds}_{split}"
        out = os.path.join(CACHE, "ms", tag, f"{sp}_K{K}_T{lt:g}{clf_suffix}{GSUF}{'_aligned' if aligned else ''}.npz")
        if os.path.exists(out):
            print("[skip]", out)
            continue
        dset = ImageList(sp, PRE)
        N = len(dset)
        keys = ("al_logit", "al_prob", "al_text", "al_logit_top4") if aligned else ("pmax", "ptext", "cls")
        res = {k: np.zeros((N, C) if aligned else (N, NV, C), dtype=np.float16) for k in keys}
        dl = DataLoader(dset, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
        t0, i = time.time(), 0
        for x, _ in tqdm(dl, desc=f"ms:{sp}"):
            x = x.to(device, non_blocking=True)
            B = x.shape[0]
            v = grid_crops(x)  # [B*NV,3,224,224]
            f = patch_features(pmodel, "scclip", v, device)  # [B*NV,196,512] normalised
            lg = (f.half() @ W + b).float() / agg.GDA_TEMP
            if aligned:  # LoCo-style spatially aligned averaging across scales, then softmax, then spatial max
                L4 = lg.view(B, NV, 14, 14, C)
                ml = aligned_merge(L4).flatten(1, 2)  # [B,G*G,C] merged logits
                pl = F.softmax(ml, -1)
                res["al_logit"][i:i + B] = pl.amax(1).cpu().numpy()
                res["al_logit_top4"][i:i + B] = pl.topk(4, dim=1).values.mean(1).cpu().numpy()
                res["al_prob"][i:i + B] = aligned_merge(F.softmax(L4, -1)).flatten(1, 2).amax(1).cpu().numpy()
                tl = (f @ text.T).view(B, NV, 14, 14, C)
                res["al_text"][i:i + B] = aligned_merge(tl).flatten(1, 2).amax(1).cpu().numpy()
                i += B
                continue
            res["pmax"][i:i + B] = F.softmax(lg, -1).amax(1).view(B, NV, C).cpu().numpy()
            res["ptext"][i:i + B] = (f @ text.T).amax(1).view(B, NV, C).cpu().numpy()
            cv = F.normalize(vmodel.encode_image(v).float(), dim=-1)
            res["cls"][i:i + B] = (cv @ text.T).view(B, NV, C).cpu().numpy()
            i += B
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, **res)
        print(json.dumps(dict(split=sp, n=N, seconds=time.time() - t0, views=NV)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--aligned", action="store_true", help="LoCo-style aligned multi-scale maps (no CLS)")
    ap.add_argument("--clf-suffix", default="", help="e.g. _msall: classifier learned by pvcl_ms")
    a = ap.parse_args()
    run(a.dataset, a.splits, a.bs, aligned=a.aligned, clf_suffix=a.clf_suffix)
