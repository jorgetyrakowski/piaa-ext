"""I5: local [CLS] for SigLIP2-SO400M. One centre crop of side 2R (R = the model's input size) is split into a 2x2 grid;
the global view is the same crop resized to R. Stores the 5 normalised embeddings per image:
cache/cls_SIGLIP2loc/<ds>_<split>.npy [N, 5, D] fp16 (view 0 = global, 1..4 = crops).
Same idea as the B/16 local [CLS] ((global + max over crops) / 2 of the text cosines), on the strongest backbone.
Cost: 5 SO400M forward passes per image.

  python -m piaa_ext.siglip_local --dataset voc07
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
from torchvision import transforms

from .datasets import ImageList
from .extract import CACHE

NAME, PRE = "ViT-SO400M-14-SigLIP2", "webli"


@torch.no_grad()
def main(ds, bs=32, workers=4):
    model, _, pre_val = open_clip.create_model_and_transforms(NAME, pretrained=PRE, device="cuda")
    model = model.eval().half()
    R = model.visual.image_size if isinstance(model.visual.image_size, int) else model.visual.image_size[0]
    norm = [t for t in pre_val.transforms if isinstance(t, transforms.Normalize)][0]
    pre = transforms.Compose([transforms.Resize(2 * R, interpolation=transforms.InterpolationMode.BICUBIC),
                              transforms.CenterCrop(2 * R), transforms.ToTensor(), norm])
    print("input size", R, "normalize", norm, flush=True)
    for split in ("train", "test"):
        out = os.path.join(CACHE, "cls_SIGLIP2loc", f"{ds}_{split}.npy")
        if os.path.exists(out):
            print("[skip]", out)
            continue
        dset = ImageList(f"{ds}_{split}", pre)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        A, i, t0 = None, 0, time.time()
        for x, _ in DataLoader(dset, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True):
            x = x.cuda().half()
            views = [F.interpolate(x, size=(R, R), mode="bicubic", align_corners=False, antialias=True)]
            views += [x[:, :, a * R:(a + 1) * R, b * R:(b + 1) * R] for a in range(2) for b in range(2)]
            v = torch.stack(views, 1).flatten(0, 1)
            e = F.normalize(model.encode_image(v).float(), dim=-1).view(x.shape[0], 5, -1).cpu().numpy()
            if A is None:
                A = np.lib.format.open_memmap(out + ".tmp", mode="w+", dtype=np.float16, shape=(len(dset), 5, e.shape[-1]))
            A[i:i + len(e)] = e
            i += len(e)
            if (i // bs) % 64 == 0:
                A.flush()
        A.flush()
        del A
        os.replace(out + ".tmp", out)
        print(json.dumps(dict(split=f"{ds}_{split}", n=len(dset), img_s=round(len(dset) / (time.time() - t0), 1))), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    main(a.dataset)
