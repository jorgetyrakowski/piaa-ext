"""Feature caches (one pass per split, L2-normalised fp16 .npy files in $PIAA_CACHE).

  scclip/<split>.npy          [N, 196, 512]  SC-CLIP ViT-B/16 patch features of the single 224 px view (batch fix)
  cls/<split>.npy             [N, 512]       CLIP ViT-B/16 image embedding ([CLS] branch of PIAA)
  valid/<split>.npy           [N] bool       image could be read
  cls_L14|cls_EVAL14|cls_SIGLIP2/<split>.npy  global embeddings of CLIP-L/14, EVA02-L/14, SigLIP2-SO400M
  cls_SIGLIP2loc/<split>.npy  [N, 5, D]      SigLIP2 global view + 2x2 grid of a 2R centre crop
  text/<ds>_<tag>.pt                         "a photo of a {}" text embeddings of each encoder
"""
import json
import mmap
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from .config import CACHE, PREPROCESS
from .data import ImageList, classes_of
from .encoders import PRETRAINED, load_clip, load_scclip, patch_features, text_features
from .text import SINGLE, text_set


def _release(arr):
    """Flush a memmap and drop its pages from this process (keeps memory bounded on big splits)."""
    arr.flush()
    mm = getattr(arr, "_mmap", None)
    if mm is not None and hasattr(mm, "madvise"):
        mm.madvise(mmap.MADV_DONTNEED)


def _open(path, shape):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return np.lib.format.open_memmap(path + ".tmp", mode="w+", dtype=np.float16, shape=shape)


@torch.no_grad()
def single_scale(ds, bs=128, workers=8, device="cuda"):
    """SC-CLIP patch features + CLIP B/16 [CLS] of the single 224 px view, for train and test."""
    text_set(ds, "single")
    vmodel, pmodel = load_clip("ViT-B/16", device), load_scclip(device)
    for split in (f"{ds}_train", f"{ds}_test"):
        p_out, c_out = os.path.join(CACHE, "scclip", f"{split}.npy"), os.path.join(CACHE, "cls", f"{split}.npy")
        if os.path.exists(p_out) and os.path.exists(c_out):
            print(f"[skip] {split}")
            continue
        dset = ImageList(split, PREPROCESS)
        n = len(dset)
        P, Cm = _open(p_out, (n, 196, 512)), _open(c_out, (n, 512))
        valid = np.zeros(n, dtype=bool)
        t0, i = time.time(), 0
        for nb, (x, ok) in enumerate(tqdm(DataLoader(dset, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True), desc=split)):
            x = x.to(device, non_blocking=True)
            b = x.shape[0]
            P[i:i + b] = patch_features(pmodel, x).cpu().numpy().astype(np.float16)
            Cm[i:i + b] = F.normalize(vmodel.encode_image(x).float(), dim=-1).cpu().numpy()
            valid[i:i + b] = ok.numpy()
            i += b
            if nb % 8 == 7:
                _release(P)
                _release(Cm)
        for arr, path in ((P, p_out), (Cm, c_out)):
            arr.flush()
            del arr
            os.replace(path + ".tmp", path)
        os.makedirs(os.path.join(CACHE, "valid"), exist_ok=True)
        np.save(os.path.join(CACHE, "valid", f"{split}.npy"), valid)
        print(json.dumps(dict(split=split, n=n, n_valid=int(valid.sum()), seconds=round(time.time() - t0))), flush=True)


def _write_global(ds, tag, encode, pre, bs, workers):
    for split in ("train", "test"):
        out = os.path.join(CACHE, f"cls_{tag}", f"{ds}_{split}.npy")
        if os.path.exists(out):
            print("[skip]", out)
            continue
        dset = ImageList(f"{ds}_{split}", pre)
        A, i, t0 = None, 0, time.time()
        for x, _ in DataLoader(dset, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True):
            e = encode(x).cpu().numpy()
            if A is None:
                A = _open(out, (len(dset),) + e.shape[1:])
            A[i:i + len(e)] = e
            i += len(e)
        A.flush()
        del A
        os.replace(out + ".tmp", out)
        print(json.dumps(dict(split=f"{ds}_{split}", tag=tag, n=len(dset), seconds=round(time.time() - t0))), flush=True)


@torch.no_grad()
def global_embeddings(ds, bs=128, workers=6, device="cuda"):
    """Global image embeddings + text embeddings of CLIP-L/14, EVA02-L/14 and SigLIP2-SO400M."""
    import open_clip
    names = classes_of(ds)
    os.makedirs(os.path.join(CACHE, "text"), exist_ok=True)
    # CLIP ViT-L/14 (OpenAI weights, the same 224 px view)
    vm = load_clip("ViT-L/14", device)
    tp = os.path.join(CACHE, "text", f"{ds}_L14.pt")
    if not os.path.exists(tp):
        torch.save(text_features(vm, names, SINGLE, device).cpu(), tp)
    _write_global(ds, "L14", lambda x, m=vm: F.normalize(m.encode_image(x.to(device)).float(), dim=-1), PREPROCESS, bs, workers)
    del vm
    # open_clip models; EVA02 with the CLIP preprocessing, SigLIP2 with its own (mean / std 0.5)
    for name, tag in (("EVA02-L-14", "EVAL14"), ("ViT-SO400M-14-SigLIP2", "SIGLIP2")):
        model, _, pre_val = open_clip.create_model_and_transforms(name, pretrained=PRETRAINED[name], device=device)
        model = model.eval().half()
        tok = open_clip.get_tokenizer(name)
        tp = os.path.join(CACHE, "text", f"{ds}_{tag}.pt")
        if not os.path.exists(tp):
            t = F.normalize(model.encode_text(tok([f"a photo of a {c}" for c in names]).to(device)).float(), dim=-1)
            torch.save(t.cpu(), tp)
        pre = pre_val if tag == "SIGLIP2" else PREPROCESS
        _write_global(ds, tag, lambda x, m=model: F.normalize(m.encode_image(x.to(device).half()).float(), dim=-1), pre, bs, workers)
        if tag == "SIGLIP2":
            siglip_local(ds, model, pre_val, device=device)
        del model


@torch.no_grad()
def siglip_local(ds, model, pre_val, bs=32, workers=4, device="cuda"):
    """SigLIP2 on a 2R centre crop: the crop resized to R (view 0) and its 2x2 grid (views 1-4)."""
    R = model.visual.image_size if isinstance(model.visual.image_size, int) else model.visual.image_size[0]
    norm = [t for t in pre_val.transforms if isinstance(t, transforms.Normalize)][0]
    pre = transforms.Compose([transforms.Resize(2 * R, interpolation=transforms.InterpolationMode.BICUBIC),
                              transforms.CenterCrop(2 * R), transforms.ToTensor(), norm])

    def encode(x):
        x = x.to(device).half()
        views = [F.interpolate(x, size=(R, R), mode="bicubic", align_corners=False, antialias=True)]
        views += [x[:, :, a * R:(a + 1) * R, b * R:(b + 1) * R] for a in range(2) for b in range(2)]
        return F.normalize(model.encode_image(torch.stack(views, 1).flatten(0, 1)).float(), dim=-1).view(x.shape[0], 5, -1)
    _write_global(ds, "SIGLIP2loc", encode, pre, bs, workers)
