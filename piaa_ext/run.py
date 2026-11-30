"""Learn PVCL from cached train features, build GDA logit maps, evaluate aggregations.

  python -m piaa_ext.run --dataset voc07 --backbone scclip            # upstream protocol
  python -m piaa_ext.run --dataset coco --backbone scclip_nofix
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import torch

from . import aggregate as agg
from .datasets import ROOT, label_matrix
from .extract import CACHE
from .metrics import mAP
from .pvcl import gda_logit_maps, learn_pvcl

# learn.py per-dataset Stage-II temperatures (hidden hyper-parameter)
UPSTREAM_LEARN_TEMP = {"voc07": 100.0, "voc12": 100.0, "coco": 0.01, "nus": 500.0}
RESULTS = os.path.join(ROOT, "results")


def git_hash():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "nogit"


def load_feats(tag, split):
    return np.load(os.path.join(CACHE, tag, f"{split}.npy"), mmap_mode="r")


def load_valid(split):
    p = os.path.join(CACHE, "valid", f"{split}.npy")
    return np.load(p) if os.path.exists(p) else None


def get_classifier(dataset, tag, K, learn_temp, device="cuda", force=False):
    path = os.path.join(CACHE, "clf", tag, f"{dataset}_K{K}_T{learn_temp:g}.pt")
    if os.path.exists(path) and not force:
        return torch.load(path)
    t0 = time.time()
    text = torch.load(os.path.join(CACHE, "text", f"{dataset}.pt"))
    W, b, info = learn_pvcl(load_feats(tag, f"{dataset}_train"), text, K=K, temperature=learn_temp,
                            device=device, valid=load_valid(f"{dataset}_train"), return_info=True)
    info.pop("mus")
    d = dict(W=W.cpu(), b=b.cpu(), info=info, seconds=time.time() - t0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(d, path)
    return d


def get_maps(dataset, tag, split, clf_name, W, b, device="cuda"):
    path = os.path.join(CACHE, "maps", tag, f"{split}_{clf_name}.npy")
    if os.path.exists(path):
        return np.load(path, mmap_mode="r")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    feats = load_feats(tag, split)
    out = np.lib.format.open_memmap(path + ".tmp", mode="w+", dtype=np.float16,
                                    shape=(feats.shape[0], feats.shape[1], W.shape[1]))
    gda_logit_maps(feats, W, b, device=device, out=out)
    out.flush()
    del out
    os.replace(path + ".tmp", path)
    return np.load(path, mmap_mode="r")


def cls_logits(dataset, split, device="cuda"):
    text = torch.load(os.path.join(CACHE, "text", f"{dataset}.pt")).to(device).float()
    c = torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{split}.npy"))).to(device).float()
    return c @ text.T


def save_result(entry):
    os.makedirs(RESULTS, exist_ok=True)
    entry.update(git=git_hash(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(RESULTS, "runs.jsonl"), "a") as f:
        f.write(json.dumps(entry) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--backbone", default="scclip", help="cache tag, e.g. scclip, scclip_nofix, sclip")
    ap.add_argument("--K", type=int, default=512)
    ap.add_argument("--learn-temp", type=float)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ds, tag = a.dataset, a.backbone
    lt = a.learn_temp if a.learn_temp is not None else UPSTREAM_LEARN_TEMP[ds]

    clf = get_classifier(ds, tag, a.K, lt, force=a.force)
    clf_name = f"K{a.K}_T{lt:g}"
    maps = torch.from_numpy(np.ascontiguousarray(get_maps(ds, tag, f"{ds}_test", clf_name, clf["W"], clf["b"])))
    cl = cls_logits(ds, f"{ds}_test").cpu()
    y = label_matrix(f"{ds}_test")
    v = load_valid(f"{ds}_test")
    if v is not None and not v.all():
        print(f"[warn] {int((~v).sum())} unreadable test images excluded")
        maps, cl, y = maps[v], cl[v], y[v]

    t = agg.UPSTREAM_TEST_TEMPS[ds]
    rows = {}
    s, parts = agg.paa_upstream(maps, cl, t["cls"], t["patch"])
    rows["PIAA (upstream PAA)"] = mAP(s, y)[0]
    rows["PVCL only (alpha=1)"] = mAP(parts["s_patch"], y)[0]
    rows["CLS only"] = mAP(parts["s_cls"], y)[0]
    for k, m in rows.items():
        print(f"{ds:6s} {tag:14s} {k:24s} mAP={m:6.2f}")
    save_result(dict(dataset=ds, backbone=tag, K=a.K, learn_temp=lt, clf_info=clf["info"],
                     learn_seconds=clf["seconds"], results=rows))


if __name__ == "__main__":
    main()
