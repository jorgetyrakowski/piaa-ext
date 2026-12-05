"""Where to look: 30 grid crops of the centre square and 30 of the full frame, scored in one pass.

  centre   resize the shorter side to 672 px, centre crop 672 x 672 (the area PIAA's single view covers)
  squash   the whole frame resized to 672 x 672 (aspect ratio not preserved), so objects near the borders are seen
Each set is cut into 1x1, 2x2, 3x3 and 4x4 grids (30 crops), each resized to 224 px; crop 0 of `centre` is the
single view of the baseline.

The crop pass computes, for every crop, the max over patches of softmax(GDA logits / 500) for every patch head:
  up_<text>_T<T>   PIAA's PVCL bank, text set in {single, scene, mix}, Stage-II T in {authors', 100, 0.1}
  fmb<b>_<text>    the diverse (frequency-matched) bank on context-subtracted patches, beta in {0, 0.5}
and the B/16 [CLS] embedding of every crop. Output, $PIAA_CACHE/msf_final/<ds>_<split>_<set>/:
  pmax_<head>.npy  [N, 30, C] fp16      cls_emb.npy  [N, 30, 512] fp16      DONE (metadata)
"""
import itertools
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from .bank import BANK_BETAS, GDA_T, DiverseBankCollector, diverse_bank_head, sub
from .config import CACHE, CLIP_MEAN, CLIP_STD, UPSTREAM_LEARN_TEMP
from .data import ImageList, label_matrix, load_feats, load_valid
from .encoders import enable_shared_cls, load_scclip, patch_features, shared_cls
from .metrics import mAP
from .pvcl import Stage1Accumulator, finish_pvcl, iter_chunks
from .text import PATCH_TEXTS, texts

OUT = os.path.join(CACHE, "msf_final")
BIG, GRIDS = 672, (1, 2, 3, 4)
NV = sum(g * g for g in GRIDS)  # 30
CHUNK = 512
TPS_HEAD, TCS_HEAD = (50, 100, 200, 400, 800, 1600), (10, 20, 40, 80)  # baseline fusion grid for the pseudo-labels
NORM = transforms.Normalize(CLIP_MEAN, CLIP_STD)
SETS = {
    "centre": transforms.Compose([transforms.Resize(BIG, interpolation=transforms.InterpolationMode.BICUBIC),
                                  transforms.CenterCrop(BIG), transforms.ToTensor(), NORM]),
    "squash": transforms.Compose([transforms.Resize((BIG, BIG), interpolation=transforms.InterpolationMode.BICUBIC),
                                  transforms.ToTensor(), NORM]),
}
sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731


class Both:
    """Transform that returns the stacked crop sets of one image."""

    def __init__(self, names):
        self.names = names

    def __call__(self, im):
        return torch.stack([SETS[n](im) for n in self.names])


def grid_crops(x):
    """x [B, 3, 672, 672] -> [B * 30, 3, 224, 224]: 1x1, 2x2, 3x3, 4x4 grids, row-major."""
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


def stage2_temps(ds):
    return sorted({UPSTREAM_LEARN_TEMP[ds], 100.0, 0.1}, reverse=True)


@torch.no_grad()
def build_heads(ds):
    """Every patch head from the single-scale train cache -> (texts, {name: (W, b, beta)}, info)."""
    TX = texts(ds)
    Ta = UPSTREAM_LEARN_TEMP[ds]
    f, v = load_feats("scclip", f"{ds}_train"), load_valid(f"{ds}_train")
    m = torch.from_numpy(v).cuda() if v is not None and not v.all() else None
    Y = label_matrix(f"{ds}_train").cuda()
    Y = Y[m] if m is not None else Y
    ce = torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_train.npy"))).cuda().float()
    ce = ce[m] if m is not None else ce
    heads, info = {}, {}
    for t in PATCH_TEXTS:
        text = TX[t]
        acc = Stage1Accumulator(text, 512)
        cols = {b: DiverseBankCollector(text) for b in BANK_BETAS}
        xs = []
        for _, x in iter_chunks(f, CHUNK, "cuda", v):
            acc.update(x.reshape(-1, x.shape[-1]))
            for b, col in cols.items():
                col.update(sub(x, b))
            xs.append(x[::97].reshape(-1, x.shape[-1]))
        xs = torch.cat(xs)
        vecs, probs = acc.bank()
        base = None
        for T in stage2_temps(ds):
            W, b, inf = finish_pvcl(vecs, probs, text, T, return_info=True)
            heads[f"up_{t}_T{T:g}"] = (W, b, 0.0)
            if T == Ta:
                base = dict(W=W, b=b, mus=inf["mus"], n0=inf["stage3"],
                            has=torch.tensor([c > 0 for c in inf["per_class"]], device="cuda"))
        del acc, vecs, probs
        # this text's baseline (PVCL at the authors' T + global [CLS], fusion temps on train) -> pseudo-label counts
        W0, b0 = base["W"].half(), base["b"].half()
        P = torch.cat([F.softmax((x.half() @ W0 + b0).float() / GDA_T, -1).amax(1) for _, x in iter_chunks(f, CHUNK, "cuda", v)])
        cl = ce @ text.T
        fuse = lambda k: 0.9 * sp(P, k[0]) + 0.1 * sp(cl, k[1])  # noqa: E731
        k0 = max(itertools.product(TPS_HEAD, TCS_HEAD), key=lambda k: mAP(fuse(k), Y))
        S0 = fuse(k0)
        n_c = torch.bincount(S0.argmax(1), minlength=text.shape[0])
        info[t] = dict(b0_temps=list(k0), b0_train=round(mAP(S0, Y), 3), n_c=[int(n_c.min()), int(n_c.max())])
        for b in BANK_BETAS:
            D = xs.shape[-1]
            W, bb, info[t][f"fmb{b:g}"] = diverse_bank_head(cols[b], n_c, base, sub(xs.view(-1, 196, D), b).reshape(-1, D), xs)
            heads[f"fmb{b:g}_{t}"] = (W, bb, b)
        del cols, xs
        print(f"{ds} [{t}] {info[t]}", flush=True)
        torch.cuda.empty_cache()
    return TX, {h: (W.cuda().half(), b.cuda().half(), beta) for h, (W, b, beta) in heads.items()}, info


@torch.no_grad()
def crop_pass(ds, splits=("train", "test"), sets=("centre", "squash"), bs=12, workers=6):
    """One SC-CLIP pass over the crops of every image; writes $PIAA_CACHE/msf_final/."""
    TX, heads, info = build_heads(ds)
    names = sorted(heads)
    C = TX["single"].shape[0]
    model = enable_shared_cls(load_scclip())
    for split in splits:
        dirs = {n: os.path.join(OUT, f"{ds}_{split}_{n}") for n in sets}
        todo = [n for n in sets if not os.path.exists(os.path.join(dirs[n], "DONE"))]
        if not todo:
            print("[skip]", ds, split)
            continue
        dset = ImageList(f"{ds}_{split}", Both(todo))
        N = len(dset)
        out = {}
        for n in todo:
            os.makedirs(dirs[n], exist_ok=True)
            mk = lambda name, shape, n=n: np.lib.format.open_memmap(os.path.join(dirs[n], name + ".npy"), mode="w+", dtype=np.float16, shape=shape)  # noqa: E731
            out[n] = {"cls_emb": mk("cls_emb", (N, NV, 512)), **{h: mk("pmax_" + h, (N, NV, C)) for h in names}}
        t0, i = time.time(), 0
        for x, _ in DataLoader(dset, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True):
            x = x.cuda(non_blocking=True)
            B = x.shape[0]
            for si, n in enumerate(todo):
                fv = patch_features(model, grid_crops(x[:, si]))  # [B*30, 196, 512]
                out[n]["cls_emb"][i:i + B] = F.normalize(shared_cls(model).float(), dim=-1).view(B, NV, -1).cpu().numpy()
                xb = {b: sub(fv, b).half() for b in {h[2] for h in heads.values()}}
                for h in names:
                    W, bb, beta = heads[h]
                    out[n][h][i:i + B] = F.softmax((xb[beta] @ W + bb).float() / GDA_T, -1).amax(1).view(B, NV, C).cpu().numpy()
                del fv, xb
            i += B
        for n in todo:
            for a in out[n].values():
                a.flush()
            with open(os.path.join(dirs[n], "DONE"), "w") as fh:
                fh.write(json.dumps(dict(n=N, views=NV, heads=names, info=info, seconds=time.time() - t0)))
        print(json.dumps(dict(ds=ds, split=split, sets=todo, n=N, seconds=round(time.time() - t0))), flush=True)
        del out
