"""H2: PVCL whose Stage-I bank is built from MULTI-SCALE crops of the (unlabeled) train split.

  python -m piaa_ext.pvcl_ms --dataset voc07 --views all      # 14 views (1x1+2x2+3x3)
Saves cache/clf/scclip/<ds>_K<K>_T<lt>_ms<views>.pt (same format as run.get_classifier).
"""
import argparse
import os
import time

import torch
from torch.utils.data import DataLoader

from .datasets import ImageList
from .extract import CACHE, load_backbone, patch_features
from .multiscale import NV, PRE, grid_crops
from .pvcl import Stage1Accumulator, finish_pvcl
from .run import UPSTREAM_LEARN_TEMP

VIEWS = {"all": list(range(NV)), "local": list(range(1, NV)), "g+2x2": list(range(5))}


@torch.no_grad()
def main(ds, views="all", K=512, bs=24, workers=6, device="cuda"):
    lt = UPSTREAM_LEARN_TEMP[ds]
    path = os.path.join(CACHE, "clf", "scclip", f"{ds}_K{K}_T{lt:g}_ms{views}.pt")
    if os.path.exists(path):
        print("[skip]", path)
        return
    text = torch.load(os.path.join(CACHE, "text", f"{ds}.pt")).to(device).float()
    model = load_backbone("scclip", device, batch_fix=True)
    acc = Stage1Accumulator(text, K)
    sel = torch.tensor(VIEWS[views], device=device)
    dl = DataLoader(ImageList(f"{ds}_train", PRE), batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
    t0 = time.time()
    for x, ok in dl:
        x = x.to(device, non_blocking=True)
        B = x.shape[0]
        f = patch_features(model, "scclip", grid_crops(x), device).view(B, NV, -1, 512)
        f = f[ok.to(device)][:, sel]
        acc.update(f.reshape(-1, 512))
    vecs, probs = acc.bank()
    W, b, info = finish_pvcl(vecs, probs, text, lt, return_info=True)
    info.pop("mus")
    torch.save(dict(W=W.cpu(), b=b.cpu(), info=info, seconds=time.time() - t0, views=views), path)
    print(dict(ds=ds, views=views, stage1=info["stage1"], stage3=info["stage3"], seconds=round(time.time() - t0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--views", default="all", choices=list(VIEWS))
    a = ap.parse_args()
    main(a.dataset, a.views)
