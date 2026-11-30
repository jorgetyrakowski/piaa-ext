"""B1: compute-matched baselines for multi-scale PIAA. One SC-CLIP B/16 pass on the whole (center-cropped) image at
higher resolution (positional embeddings interpolated by SC-CLIP), and hflip TTA at 224. PVCL classifier = the
single-scale one (as for the crops). Saves pooled max-patch GDA probs [N,C] + measured throughput.

  python -m explore.compute_matched extract --dataset voc07 --res 448
  python -m explore.compute_matched eval --dataset voc07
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
from torchvision import transforms

from piaa_ext import aggregate as agg
from piaa_ext.datasets import ImageList, label_matrix
from piaa_ext.extract import CACHE, load_backbone, patch_features
from piaa_ext.metrics import ap_per_class
from piaa_ext.run import UPSTREAM_LEARN_TEMP, load_valid

NORM = transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))


def pre(res):
    return transforms.Compose([transforms.Resize(res, interpolation=transforms.InterpolationMode.BICUBIC),
                               transforms.CenterCrop(res), transforms.ToTensor(), NORM])


@torch.no_grad()
def extract(ds, res, flip=False, bs=None, workers=6):
    lt = UPSTREAM_LEARN_TEMP[ds]
    clf = torch.load(f"{CACHE}/clf/scclip/{ds}_K512_T{lt:g}.pt")
    W, b = clf["W"].cuda().half(), clf["b"].cuda().half()
    model = load_backbone("scclip", "cuda", batch_fix=True)
    bs = bs or {224: 128, 448: 32, 672: 8}[res]
    tag = f"r{res}{'_flip' if flip else ''}"
    for split in ("train", "test"):
        out = f"{CACHE}/cm/{ds}_{split}_{tag}.pt"
        if os.path.exists(out):
            print("[skip]", out)
            continue
        dl = DataLoader(ImageList(f"{ds}_{split}", pre(res)), batch_size=bs, shuffle=False, num_workers=workers,
                        pin_memory=True)
        r, t0, n = [], time.time(), 0
        for x, _ in dl:
            x = x.cuda(non_blocking=True)
            f = patch_features(model, "scclip", x, "cuda").half()
            p = F.softmax((f @ W + b).float() / agg.GDA_TEMP, -1).amax(1)
            if flip:
                f2 = patch_features(model, "scclip", torch.flip(x, dims=[3]), "cuda").half()
                p = (p + F.softmax((f2 @ W + b).float() / agg.GDA_TEMP, -1).amax(1)) / 2
            r.append(p.cpu())
            n += x.shape[0]
        torch.cuda.synchronize()
        dt = time.time() - t0
        os.makedirs(os.path.dirname(out), exist_ok=True)
        torch.save(dict(pmax=torch.cat(r), seconds=dt, img_s=n / dt), out)
        print(json.dumps(dict(split=f"{ds}_{split}", tag=tag, img_s=round(n / dt, 1))), flush=True)


def evaluate(ds):
    sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
    text = torch.load(f"{CACHE}/text/{ds}.pt").cuda().float()
    rows = []
    for tag in ("r224", "r224_flip", "r448", "r672"):
        if not os.path.exists(f"{CACHE}/cm/{ds}_test_{tag}.pt"):
            continue
        R = {}
        for s in ("train", "test"):
            d = torch.load(f"{CACHE}/cm/{ds}_{s}_{tag}.pt")
            p = d["pmax"].cuda().float()
            c = torch.from_numpy(np.load(f"{CACHE}/cls/{ds}_{s}.npy")).cuda().float() @ text.T
            y = label_matrix(f"{ds}_{s}").cuda()
            v = load_valid(f"{ds}_{s}")
            if v is not None and not v.all():
                m = torch.from_numpy(v).cuda()
                p, c, y = p[m], c[m], y[m]
            for Tp, Tc in itertools.product((50, 100, 200, 400, 800), (10, 20, 40, 80)):
                R[(s, Tp, Tc)] = float(ap_per_class(0.9 * sp(p, Tp) + 0.1 * sp(c, Tc), y).nanmean())
            R[(s, "img_s")] = d["img_s"]
        k = max(itertools.product((50, 100, 200, 400, 800), (10, 20, 40, 80)), key=lambda t: R[("train",) + t])
        rows.append((tag, R[("test",) + k], k, R[("test", "img_s")]))
        print(f"{ds} {tag:10s} test={R[('test',) + k]:.2f} temps={k} throughput={R[('test', 'img_s')]:.1f} img/s (SC-CLIP only)")
    json.dump(rows, open(f"results/compute_matched_{ds}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "eval"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--flip", action="store_true")
    a = ap.parse_args()
    extract(a.dataset, a.res, a.flip) if a.cmd == "extract" else evaluate(a.dataset)
