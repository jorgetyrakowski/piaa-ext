"""A + B + C without SigLIP2 scoring: bank + [CLS] head (A), context subtraction + evidence scaling (B), text + similar
images (C), with the [CLS] ensemble off. Crop-free: only PIAA's single centre view is extracted.

Same data, search and protocol as `versions` (every choice on training labels, test evaluated once, paired bootstrap).
View 0 is made exactly as in `crops` (672 px centre crop, then 224 px), so the numbers are comparable with
results/versions.json. B0 and light_sig are re-run as checks of the setup.
Variants:
  abc        text, bank, head, xi, es         SigLIP2 only finds the similar images of C
  abc_noxi   text, bank, head, es             no SigLIP2 anywhere (C keeps only the class descriptions)
  light_sig  abc + SigLIP2 scoring            check: must match results/versions.json
  a, ab      the steps towards abc: A = bank without context subtraction + [CLS] head; ab adds context subtraction
             and evidence scaling
  no_*       abc with one part or component left out (compared with abc). Context subtraction only exists on our
             bank, so leaving out the bank (no_A, no_bank) also leaves out context subtraction.
Test predictions are saved to $PIAA_CACHE/preds_no_siglip_scoring/<ds>.pt.

  python -m piaa_ext.no_siglip_scoring voc07 voc12 coco nus    -> results/no_siglip_scoring.json
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import crops
from . import evaluate as ev
from .config import CACHE, PREPROCESS, RESULTS
from .cross_image import emb, knn
from .data import ImageList, classes_of, label_matrix
from .metrics import mAP
from .text import SINGLE, text_set, texts

ABC = {"text", "bank", "head", "xi", "es"}
OUT = os.path.join(RESULTS, "no_siglip_scoring.json")
PRED = os.path.join(CACHE, "preds_no_siglip_scoring")
ALLB, NOCS = ["up", "fmb0", "fmb0.5"], ["up", "fmb0"]  # bank options with / without context subtraction
STEPS = {"a": ({"bank", "head"}, NOCS), "ab": ({"bank", "head", "es"}, ALLB), "abc": (ABC, ALLB),
         "abc_noxi": (ABC - {"xi"}, ALLB), "light_sig": (None, ALLB),
         "no_A": (ABC - {"bank", "head"}, ALLB), "no_B": (ABC - {"es"}, NOCS), "no_C": (ABC - {"text", "xi"}, ALLB),
         "no_bank": (ABC - {"bank"}, ALLB), "no_head": (ABC - {"head"}, ALLB), "no_cs": (ABC, NOCS),
         "no_es": (ABC - {"es"}, ALLB), "no_text": (ABC - {"text"}, ALLB)}  # no_xi = abc_noxi
W = int(os.environ.get("PIAA_WORKERS", 10))


@torch.no_grad()
def single_scale(ds, bs=128):
    """extract.single_scale, closing the memmaps before the rename (needed on Windows)."""
    from .encoders import load_clip, load_scclip, patch_features
    text_set(ds, "single")
    vm = pm = None
    for split in (f"{ds}_train", f"{ds}_test"):
        paths = [os.path.join(CACHE, t, f"{split}.npy") for t in ("scclip", "cls", "valid")]
        if all(os.path.exists(q) for q in paths):
            continue
        if vm is None:
            vm, pm = load_clip("ViT-B/16"), load_scclip()
        for q in paths:
            os.makedirs(os.path.dirname(q), exist_ok=True)
        dset = ImageList(split, PREPROCESS)
        n, i, t0 = len(dset), 0, time.time()
        P = np.lib.format.open_memmap(paths[0] + ".tmp", mode="w+", dtype=np.float16, shape=(n, 196, 512))
        C, valid = np.zeros((n, 512), np.float16), np.zeros(n, bool)
        for x, ok in DataLoader(dset, batch_size=bs, num_workers=W, pin_memory=True):
            x, b = x.cuda(non_blocking=True), len(ok)
            P[i:i + b] = patch_features(pm, x).cpu().numpy().astype(np.float16)
            C[i:i + b] = F.normalize(vm.encode_image(x).float(), dim=-1).cpu().numpy()
            valid[i:i + b] = ok.numpy()
            i += b
        P.flush()
        P._mmap.close()
        del P
        np.save(paths[1], C)
        np.save(paths[2], valid)
        os.replace(paths[0] + ".tmp", paths[0])
        print(json.dumps(dict(split=split, n=n, valid=int(valid.sum()), seconds=round(time.time() - t0))), flush=True)


@torch.no_grad()
def siglip2(ds, bs=128):
    """Global SigLIP2 embeddings (extract.global_embeddings, SigLIP2 part only)."""
    tp = os.path.join(CACHE, "text", f"{ds}_SIGLIP2.pt")
    outs = {s: os.path.join(CACHE, "cls_SIGLIP2", f"{ds}_{s}.npy") for s in ("train", "test")}
    if os.path.exists(tp) and all(os.path.exists(o) for o in outs.values()):
        return
    import open_clip
    from .encoders import PRETRAINED
    name = "ViT-SO400M-14-SigLIP2"
    m, _, pre = open_clip.create_model_and_transforms(name, pretrained=PRETRAINED[name], device="cuda")
    m, tok = m.eval().half(), open_clip.get_tokenizer(name)
    torch.save(F.normalize(m.encode_text(tok([f"a photo of a {c}" for c in classes_of(ds)]).cuda()).float(), dim=-1).cpu(), tp)
    os.makedirs(os.path.dirname(outs["train"]), exist_ok=True)
    for s, o in outs.items():
        if os.path.exists(o):
            continue
        t0, A = time.time(), []
        for x, _ in DataLoader(ImageList(f"{ds}_{s}", pre), batch_size=bs, num_workers=W, pin_memory=True):
            A.append(F.normalize(m.encode_image(x.cuda(non_blocking=True).half()).float(), dim=-1).cpu().numpy().astype(np.float16))
        np.save(o, np.concatenate(A))
        print(json.dumps(dict(split=f"{ds}_{s}", tag="SIGLIP2", seconds=round(time.time() - t0))), flush=True)


def view0(ds):
    """The crop pass restricted to crop 0 of `centre`, i.e. the single view."""
    crops.GRIDS, crops.NV = (1,), 1
    crops.crop_pass(ds, sets=("centre",), bs=64, workers=W)
    torch.cuda.empty_cache()


class Data(ev.Data):
    """evaluate.Data with view 0 only and no extra encoder except SigLIP2's global view."""

    @torch.no_grad()
    def __init__(self, ds):
        self.ds, self.LTS, self.CT = ds, ev.stage2_temps(ds), texts(ds)
        self.Y, self.P, self.L, self.X, self.SV, self.Et = {}, {}, {}, {}, {}, {}
        for s in ("train", "test"):
            m = ev.mask(ds, s)
            keep = (lambda t, m=m: t[m.cuda()] if m is not None else t)
            self.Y[s] = keep(label_matrix(f"{ds}_{s}").cuda())
            d = os.path.join(ev.MSF, f"{ds}_{s}_centre")
            for h in json.load(open(os.path.join(d, "DONE")))["heads"]:
                self.P[(s, "centre", h, "view0")] = keep(torch.from_numpy(np.load(os.path.join(d, f"pmax_{h}.npy"))[:, 0]).cuda())
            e = torch.from_numpy(np.load(os.path.join(d, "cls_emb.npy"))[:, 0]).cuda().float()
            for t, T in self.CT.items():
                self.L[(s, "centre", t, "g")] = keep((e @ T.T).half())
            cs = ev.ext_cls(ds, s, "SIGLIP2")
            self.SV[s], self.Et[s] = {"cached": cs}, emb(ds, s, "SIGLIP2")
            self.X[s] = {"L14": torch.zeros_like(cs), "EVAL14": torch.zeros_like(cs)}  # weight 0 in light_sig
        E = self.Et
        self.nn_tr, self.nn_te = knn(E["train"], E["train"], loo=True), knn(E["test"], E["train"], loo=False)
        self.head = self.cls_head()


def search(D, unl, b0c, banks):
    """One variant; unl None = abc + SigLIP2 scoring. `banks` limits the bank axis when it is unlocked."""
    from .versions import search_fixed
    ax = ev.axis_options

    def limited(D_, unlocked):
        o = ax(D_, unlocked)
        o["bank"] = [x for x in o["bank"] if x in banks]
        return o
    ev.axis_options = limited
    try:
        return ev.Search(D).run(unl, b0c) if unl else search_fixed(D, ABC | {"ens"}, b0c, (0, 0, 0, 1))
    finally:
        ev.axis_options = ax


@torch.no_grad()
def run(ds):
    D, ref = Data(ds), json.load(open(os.path.join(RESULTS, "versions.json")))[ds]
    y, ytr = D.Y["test"], D.Y["train"]
    nb = 1000 if y.shape[0] < 10000 else 200
    b0c = {a: v[0] for a, v in ev.axis_options(D, set()).items()}
    ev.SV_NAMES = ("cached",)
    Z0, _, _ = ev.Search(D).run(set(), b0c)
    res = dict(B0=dict(train=mAP(Z0["train"], ytr), test=mAP(Z0["test"], y), published=ref["B0"]))
    preds, Zabc = {"B0": Z0["test"].half().cpu()}, None
    print(f"{ds} B0 {res['B0']['test']:.2f} (published {ref['B0']:.2f})", flush=True)
    for name, (unl, banks) in STEPS.items():
        Z, cfg, _ = search(D, unl, b0c, banks)
        lo, hi = ev.boot(Z["test"], Z0["test"], y, nb)
        t = mAP(Z["test"], y)
        r = res[name] = dict(train=mAP(Z["train"], ytr), test=t, d_b0=t - res["B0"]["test"], lo_b0=lo, hi_b0=hi,
                             cfg={k: str(v) for k, v in cfg.items()})
        if name == "abc":
            Zabc = Z["test"]
        elif Zabc is not None:
            r["d_abc"] = t - res["abc"]["test"]
            r["lo_abc"], r["hi_abc"] = ev.boot(Z["test"], Zabc, y, nb)
        if name == "light_sig":
            r["published"] = ref[name]["test"]
        preds[name] = Z["test"].half().cpu()
        print(f"{ds} {name:9s} test {t:.2f}  vs B0 {r['d_b0']:+.2f} [{lo:+.2f},{hi:+.2f}]"
              + (f"  vs abc {r['d_abc']:+.2f} [{r['lo_abc']:+.2f},{r['hi_abc']:+.2f}]" if "d_abc" in r else "")
              + (f"  (published {r['published']:.2f})" if "published" in r else "") + f"  {cfg}", flush=True)
    os.makedirs(PRED, exist_ok=True)
    torch.save(dict(preds=preds, y=y.cpu()), os.path.join(PRED, f"{ds}.pt"))
    return res


def main(dss):
    for ds in dss:
        t0 = time.time()
        single_scale(ds)
        siglip2(ds)
        view0(ds)
        r = run(ds)
        allr = json.load(open(OUT)) if os.path.exists(OUT) else {}
        allr[ds] = r
        with open(OUT, "w") as f:
            json.dump(allr, f, indent=1)
        torch.cuda.empty_cache()
        print(f"== {ds} done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
