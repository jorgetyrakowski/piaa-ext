"""One pass over a split -> cached, L2-normalised fp16 features (np.memmap .npy files).

  cache/cls/<split>.npy                    [N, 512]       vanilla CLIP ViT-B/16 image embedding ([CLS] branch)
  cache/<backbone>[_nofix]/<split>.npy     [N, 196, 512]  patch embeddings of the segmentation-style backbone
  cache/valid/<split>.npy                  [N] bool       image could be read
  cache/text/<dataset>.pt                  [C, 512]       'a photo of a {}' text embeddings

Usage:
  python -m piaa_ext.extract --splits voc07_train voc07_test --backbone scclip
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

from .backbones import clip as vclip
from .backbones import itaclip, sclip, scclip
from .datasets import ROOT, SPLITS, ImageList

CACHE = os.environ.get("PIAA_CACHE", os.path.join(ROOT, "cache"))
PROMPTS = ["a photo of a {}"]

PREPROCESS = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
])


def load_backbone(name, device, batch_fix=True):
    if name == "scclip":
        m, _ = scclip.load("ViT-B/16", device=device, jit=False)
        m.visual.batch_fix = batch_fix
    elif name == "sclip":
        m, _ = sclip.load("ViT-B/16", device=device)
    elif name == "itaclip":
        m, _ = itaclip.load("ViT-B/16", device=device)
    elif name == "proxy":
        from .backbones.proxy import ProxyCLIP
        return ProxyCLIP(device)
    elif name in ("evab16", "eval14"):
        from .backbones.eva_dense import EvaDense
        return EvaDense({"evab16": "EVA02-B-16", "eval14": "EVA02-L-14"}[name], device)
    elif name == "dino":  # DINOv2 ViT-B/14 tokens at 196 px (14x14 grid aligned with CLIP B/16 @224); stored [N,196,768]
        from .backbones.proxy import ProxyCLIP
        m = ProxyCLIP(device)
        m.clip = None
        return m
    else:
        raise ValueError(name)
    return m.eval()


@torch.no_grad()
def patch_features(model, name, x, device):
    if name == "proxy":
        return model.encode(x)
    if name == "dino":
        return model.vfm_feats(x)
    if name in ("evab16", "eval14"):
        return model.encode(x)
    if name == "scclip":
        f = model.encode_image(x, return_all=True)
    elif name == "itaclip":
        f = model.encode_image(x, return_all=True, attn_self=True, device=device)[:, 1:, :]
    elif name == "sclip":
        f = model.encode_image(x, return_all=True, csa=True)[:, 1:, :]
    return F.normalize(f.float(), dim=-1)


@torch.no_grad()
def text_features(model, classnames, device):
    feats = []
    for c in classnames:
        tok = vclip.tokenize([p.format(c) for p in PROMPTS]).to(device)
        f = F.normalize(model.encode_text(tok).float(), dim=-1).mean(0)
        feats.append(F.normalize(f, dim=-1))
    return torch.stack(feats)


def _release(arr):
    """Flush a np.memmap and drop its pages from this process's memory (keeps cgroup RSS + page cache small)."""
    import mmap
    arr.flush()
    mm = getattr(arr, "_mmap", None)
    if mm is not None and hasattr(mm, "madvise"):
        mm.madvise(mmap.MADV_DONTNEED)


def _open(path, shape):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return np.lib.format.open_memmap(path + ".tmp", mode="w+", dtype=np.float16, shape=shape)


def extract(splits, backbone, bs=128, workers=12, batch_fix=True, limit=None, with_cls=True, device="cuda:0",
            out_tag=None):
    tag = out_tag or (backbone if batch_fix else f"{backbone}_nofix")
    vmodel = vclip.load("ViT-B/16", device=device)[0].eval() if with_cls else None
    pmodel = load_backbone(backbone, device, batch_fix) if backbone != "none" else None
    tmodel = vmodel if vmodel is not None else pmodel
    for split in splits:
        ds_name = split.split("_")[0]
        tpath = os.path.join(CACHE, "text", f"{ds_name}.pt")
        if not os.path.exists(tpath):
            os.makedirs(os.path.dirname(tpath), exist_ok=True)
            torch.save(text_features(tmodel, SPLITS[split][2], device).cpu(), tpath)

        ds = ImageList(split, PREPROCESS)
        n = len(ds) if limit is None else min(limit, len(ds))
        if limit is not None:
            ds.ids = ds.ids[:n]
        p_out = os.path.join(CACHE, tag, f"{split}.npy") if pmodel is not None else None
        c_out = os.path.join(CACHE, "cls", f"{split}.npy") if with_cls else None
        if c_out and os.path.exists(c_out) and limit is None:
            c_out = None  # already extracted
        if p_out and os.path.exists(p_out) and limit is None:
            p_out = None
        if p_out is None and c_out is None:
            print(f"[skip] {split}: cached")
            continue
        PSHAPE = {"dino": (196, 768), "eval14": (256, 768)}
        P = _open(p_out, (n,) + PSHAPE.get(backbone, (196, 512))) if p_out else None
        Cm = _open(c_out, (n, 512)) if c_out else None
        valid = np.zeros(n, dtype=bool)
        dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
        t0, i, nb = time.time(), 0, 0
        for x, ok in tqdm(dl, desc=f"{tag}:{split}"):
            x = x.to(device, non_blocking=True)
            b = x.shape[0]
            if P is not None:
                P[i:i + b] = patch_features(pmodel, backbone, x, device).cpu().numpy().astype(np.float16)
            if Cm is not None:
                with torch.no_grad():
                    Cm[i:i + b] = F.normalize(vmodel.encode_image(x).float(), dim=-1).cpu().numpy()
            valid[i:i + b] = ok.numpy()
            i += b
            nb += 1
            if nb % 8 == 0:  # bound dirty/resident page cache of the memmaps (cgroup memory pressure -> oomd)
                for arr in (P, Cm):
                    if arr is not None:
                        _release(arr)
        dt = time.time() - t0
        for arr, path in ((P, p_out), (Cm, c_out)):
            if arr is not None:
                arr.flush()
                del arr
                os.replace(path + ".tmp", path)
        P = Cm = None
        vpath = os.path.join(CACHE, "valid", f"{split}.npy")
        os.makedirs(os.path.dirname(vpath), exist_ok=True)
        if limit is None:
            np.save(vpath, valid)
        meta = dict(split=split, backbone=tag, n=n, n_valid=int(valid.sum()), seconds=dt, bs=bs, batch_fix=batch_fix)
        print(json.dumps(meta))
        if p_out:
            with open(p_out.replace(".npy", ".json"), "w") as f:
                json.dump(meta, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--backbone", default="scclip", choices=["scclip", "sclip", "itaclip", "proxy", "dino", "evab16", "eval14", "none"])
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--no-batch-fix", action="store_true")
    ap.add_argument("--no-cls", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out-tag")
    a = ap.parse_args()
    extract(a.splits, a.backbone, a.bs, a.workers, not a.no_batch_fix, a.limit, not a.no_cls, out_tag=a.out_tag)
