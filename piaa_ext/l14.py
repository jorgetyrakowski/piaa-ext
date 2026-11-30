"""A1: PIAA with SC-CLIP on CLIP ViT-L/14 (OpenAI). Separate caches (D=768, 16x16 patches at 224).

  python -m piaa_ext.l14 extract --dataset voc07 --idx same     # SC-CLIP layer indices as in the repo (8,3,3,10)
  python -m piaa_ext.l14 extract --dataset voc07 --idx scaled   # x2 for 24 layers (17,7,7,21)
  python -m piaa_ext.l14 eval --dataset voc07 --idx same
Caches: cache/L14_<idx>/<split>.npy [N,256,768] fp16, cache/cls_L14/<split>.npy, cache/text/<ds>_L14.pt
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .backbones import clip as vclip
from .backbones import scclip
from .datasets import SPLITS, ImageList, label_matrix
from .extract import CACHE, PREPROCESS, text_features
from .metrics import ap_per_class
from .pvcl import learn_pvcl
from .run import UPSTREAM_LEARN_TEMP, load_valid

IDX = {"same": (8, 3, 3, 10), "scaled": (17, 7, 7, 21)}


def load_scclip_l14(idx, device="cuda"):
    m, _ = scclip.load("ViT-L/14", device=device, jit=False)
    v = m.visual
    v.batch_fix = True
    v.pre_adjust_idx, v.post_adjust_idx, v.multi_start_idx, v.multi_end_idx = IDX[idx]
    return m.eval()


@torch.no_grad()
def extract(ds, idx, bs=48, workers=6, device="cuda", cls_only=False):
    pm = None if cls_only else load_scclip_l14(idx, device)
    vm = vclip.load("ViT-L/14", device=device)[0].eval()
    tpath = os.path.join(CACHE, "text", f"{ds}_L14.pt")
    if not os.path.exists(tpath):
        torch.save(text_features(vm, SPLITS[f"{ds}_train"][2], device).cpu(), tpath)
    for split in ("train", "test"):
        sp = f"{ds}_{split}"
        p_out = os.path.join(CACHE, f"L14_{idx}", f"{sp}.npy")
        c_out = os.path.join(CACHE, "cls_L14", f"{sp}.npy")
        if cls_only:
            if os.path.exists(c_out):
                print("[skip]", c_out)
                continue
            dset = ImageList(sp, PREPROCESS)
            os.makedirs(os.path.dirname(c_out), exist_ok=True)
            Cm = np.lib.format.open_memmap(c_out + ".tmp", mode="w+", dtype=np.float16, shape=(len(dset), 768))
            i = 0
            for x, _ in DataLoader(dset, batch_size=128, shuffle=False, num_workers=workers, pin_memory=True):
                x = x.to(device, non_blocking=True)
                Cm[i:i + x.shape[0]] = F.normalize(vm.encode_image(x).float(), dim=-1).cpu().numpy()
                i += x.shape[0]
            Cm.flush()
            del Cm
            os.replace(c_out + ".tmp", c_out)
            print(json.dumps(dict(split=sp, cls_only=True, n=len(dset))), flush=True)
            continue
        if os.path.exists(p_out):
            print("[skip]", p_out)
            continue
        dset = ImageList(sp, PREPROCESS)
        N = len(dset)
        os.makedirs(os.path.dirname(p_out), exist_ok=True)
        os.makedirs(os.path.dirname(c_out), exist_ok=True)
        P = np.lib.format.open_memmap(p_out + ".tmp", mode="w+", dtype=np.float16, shape=(N, 256, 768))
        Cm = None if os.path.exists(c_out) else np.lib.format.open_memmap(c_out + ".tmp", mode="w+", dtype=np.float16, shape=(N, 768))
        dl = DataLoader(dset, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
        t0, i = time.time(), 0
        for x, _ in dl:
            x = x.to(device, non_blocking=True)
            b = x.shape[0]
            f = F.normalize(pm.encode_image(x, return_all=True).float(), dim=-1)
            assert f.shape[1:] == (256, 768), f.shape
            P[i:i + b] = f.cpu().numpy().astype(np.float16)
            if Cm is not None:
                Cm[i:i + b] = F.normalize(vm.encode_image(x).float(), dim=-1).cpu().numpy()
            i += b
        P.flush()
        del P
        os.replace(p_out + ".tmp", p_out)
        if Cm is not None:
            Cm.flush()
            del Cm
            os.replace(c_out + ".tmp", c_out)
        print(json.dumps(dict(split=sp, idx=idx, n=N, seconds=time.time() - t0)), flush=True)


@torch.no_grad()
def pooled(feats, W, b, chunk=512, gda_temp=500.0):
    W16, b16, out = W.cuda().half(), b.cuda().half(), []
    for s in range(0, feats.shape[0], chunk):
        x = torch.from_numpy(np.ascontiguousarray(feats[s:s + chunk])).cuda().half()
        out.append(F.softmax((x @ W16 + b16).float() / gda_temp, -1).amax(1))
    return torch.cat(out)


def evaluate(ds, idx, lts=None):
    sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
    text = torch.load(os.path.join(CACHE, "text", f"{ds}_L14.pt")).cuda().float()
    f = {s: np.load(os.path.join(CACHE, f"L14_{idx}", f"{ds}_{s}.npy"), mmap_mode="r") for s in ("train", "test")}
    cl = {s: torch.from_numpy(np.load(os.path.join(CACHE, "cls_L14", f"{ds}_{s}.npy"))).cuda().float() @ text.T
          for s in ("train", "test")}
    y = {s: label_matrix(f"{ds}_{s}").cuda() for s in ("train", "test")}
    v = {s: load_valid(f"{ds}_{s}") for s in ("train", "test")}
    lts = lts or sorted({UPSTREAM_LEARN_TEMP[ds], 100.0, 0.1})
    rows = {}
    for lt in lts:
        W, b = learn_pvcl(f["train"], text, K=512, temperature=lt, valid=v["train"])
        for gt in (100.0, 500.0, 2000.0):  # GDA logit scale changes with D -> also search the GDA softmax temperature
            R = {}
            for s in ("train", "test"):
                pm, c, yy = pooled(f[s], W, b, gda_temp=gt), cl[s], y[s]
                if v[s] is not None and not v[s].all():
                    m = torch.from_numpy(v[s]).cuda()
                    pm, c, yy = pm[m], c[m], yy[m]
                R[(s, "patch")] = float(ap_per_class(pm, yy).nanmean())
                R[(s, "cls")] = float(ap_per_class(c, yy).nanmean())
                for Tp, Tc in itertools.product((50, 100, 200, 400, 800), (10, 20, 40, 80)):
                    R[(s, Tp, Tc)] = float(ap_per_class(0.9 * sp(pm, Tp) + 0.1 * sp(c, Tc), yy).nanmean())
            k = max(((Tp, Tc) for Tp, Tc in itertools.product((50, 100, 200, 400, 800), (10, 20, 40, 80))),
                    key=lambda t: R[("train",) + t])
            rows[(lt, gt)] = (R[("train",) + k], R[("test",) + k], k, R[("test", "patch")], R[("test", "cls")])
            print(f"{ds} L14[{idx}] learnT={lt:g} gdaT={gt:g}: PIAA train={rows[(lt, gt)][0]:.2f} test={rows[(lt, gt)][1]:.2f} "
                  f"temps={k} | patch-only test={rows[(lt, gt)][3]:.2f} cls-only test={rows[(lt, gt)][4]:.2f}", flush=True)
    best = max(rows, key=lambda k: rows[k][0])
    print(f"{ds} L14[{idx}] BEST on train: learnT={best[0]:g} gdaT={best[1]:g} -> test {rows[best][1]:.2f}")
    json.dump({f"{k[0]:g}|{k[1]:g}": v for k, v in rows.items()}, open(f"results/l14_{ds}_{idx}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "eval"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--idx", default="same", choices=list(IDX))
    ap.add_argument("--cls-only", action="store_true")
    a = ap.parse_args()
    extract(a.dataset, a.idx, cls_only=a.cls_only) if a.cmd == "extract" else evaluate(a.dataset, a.idx)
