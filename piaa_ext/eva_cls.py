"""A3 (cheap form): global image embeddings ([CLS] branch) from EVA02-CLIP via open_clip, for CLS ensembling.
Uses the same 224 center-crop + CLIP normalisation as the cached branches (EVA02 uses the OpenAI mean/std).

  python -m piaa_ext.eva_cls --dataset voc07 --model EVA02-L-14
Caches: cache/cls_<tag>/<split>.npy [N,D] fp16, cache/text/<ds>_<tag>.pt
"""
import argparse
import json
import os
import time

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .datasets import SPLITS, ImageList
from .extract import CACHE, PREPROCESS

PRETRAINED = {"EVA02-L-14": "merged2b_s4b_b131k", "EVA02-B-16": "merged2b_s8b_b131k",
              "ViT-SO400M-14-SigLIP2": "webli"}
TAG = {"EVA02-L-14": "EVAL14", "EVA02-B-16": "EVAB16", "ViT-SO400M-14-SigLIP2": "SIGLIP2"}
OWN_PREPROCESS = {"ViT-SO400M-14-SigLIP2"}  # SigLIP uses mean/std 0.5 -> use the model's own transform


@torch.no_grad()
def main(ds, name, bs=128, workers=6):
    model, _, pre_val = open_clip.create_model_and_transforms(name, pretrained=PRETRAINED[name], device="cuda")
    pre = pre_val if name in OWN_PREPROCESS else PREPROCESS
    model = model.eval().half()
    if name in OWN_PREPROCESS:
        print("preprocess:", pre_val)
    tok = open_clip.get_tokenizer(name)
    tag = TAG[name]
    tp = os.path.join(CACHE, "text", f"{ds}_{tag}.pt")
    if not os.path.exists(tp):
        names = SPLITS[f"{ds}_train"][2]
        t = F.normalize(model.encode_text(tok([f"a photo of a {c}" for c in names]).cuda()).float(), dim=-1)
        torch.save(t.cpu(), tp)
    for split in ("train", "test"):
        out = os.path.join(CACHE, f"cls_{tag}", f"{ds}_{split}.npy")
        if os.path.exists(out):
            print("[skip]", out)
            continue
        dset = ImageList(f"{ds}_{split}", pre)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        A, i, t0 = None, 0, time.time()
        for x, _ in DataLoader(dset, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True):
            e = F.normalize(model.encode_image(x.cuda().half()).float(), dim=-1).cpu().numpy()
            if A is None:
                A = np.lib.format.open_memmap(out + ".tmp", mode="w+", dtype=np.float16, shape=(len(dset), e.shape[1]))
            A[i:i + len(e)] = e
            i += len(e)
        A.flush()
        del A
        os.replace(out + ".tmp", out)
        print(json.dumps(dict(split=f"{ds}_{split}", model=name, n=len(dset), img_s=round(len(dset) / (time.time() - t0), 1))), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="EVA02-L-14", choices=list(PRETRAINED))
    a = ap.parse_args()
    main(a.dataset, a.model)
