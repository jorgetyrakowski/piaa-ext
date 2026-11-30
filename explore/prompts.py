"""H3: prompt ensembling for both branches (text -> PVCL Stage I/initial means, and the [CLS] branch).
Single-scale quick test on cached features; selection on train, report test.

  python -m explore.prompts voc07
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from piaa_ext.backbones import clip as vclip
from piaa_ext.datasets import classes_of, label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.pvcl import learn_pvcl
from piaa_ext.run import UPSTREAM_LEARN_TEMP, load_feats, load_valid

# CLIP's ImageNet prompt-engineering templates (Radford et al. 2021, notebook "Prompt_Engineering_for_ImageNet")
T80 = [
    "a bad photo of a {}.", "a photo of many {}.", "a sculpture of a {}.", "a photo of the hard to see {}.",
    "a low resolution photo of the {}.", "a rendering of a {}.", "graffiti of a {}.", "a bad photo of the {}.",
    "a cropped photo of the {}.", "a tattoo of a {}.", "the embroidered {}.", "a photo of a hard to see {}.",
    "a bright photo of a {}.", "a photo of a clean {}.", "a photo of a dirty {}.", "a dark photo of the {}.",
    "a drawing of a {}.", "a photo of my {}.", "the plastic {}.", "a photo of the cool {}.",
    "a close-up photo of a {}.", "a black and white photo of the {}.", "a painting of the {}.", "a painting of a {}.",
    "a pixelated photo of the {}.", "a sculpture of the {}.", "a bright photo of the {}.", "a cropped photo of a {}.",
    "a plastic {}.", "a photo of the dirty {}.", "a jpeg corrupted photo of a {}.", "a blurry photo of the {}.",
    "a photo of the {}.", "a good photo of the {}.", "a rendering of the {}.", "a {} in a video game.",
    "a photo of one {}.", "a doodle of a {}.", "a close-up photo of the {}.", "a photo of a {}.",
    "the origami {}.", "the {} in a video game.", "a sketch of a {}.", "a doodle of the {}.",
    "a origami {}.", "a low resolution photo of a {}.", "the toy {}.", "a rendition of the {}.",
    "a photo of the clean {}.", "a photo of a large {}.", "a rendition of a {}.", "a photo of a nice {}.",
    "a photo of a weird {}.", "a blurry photo of a {}.", "a cartoon {}.", "art of a {}.",
    "a sketch of the {}.", "a embroidered {}.", "a pixelated photo of a {}.", "itap of the {}.",
    "a jpeg corrupted photo of the {}.", "a good photo of a {}.", "a plushie {}.", "a photo of the nice {}.",
    "a photo of the small {}.", "a photo of the weird {}.", "the cartoon {}.", "art of the {}.",
    "a drawing of the {}.", "a photo of the large {}.", "a black and white photo of a {}.", "the plushie {}.",
    "a dark photo of a {}.", "itap of a {}.", "graffiti of the {}.", "a toy {}.",
    "itap of my {}.", "a photo of a cool {}.", "a photo of a small {}.", "a tattoo of the {}.",
]
# the 7 "best" templates reported in the same notebook
T7 = ["itap of a {}.", "a bad photo of the {}.", "a origami {}.", "a photo of the large {}.",
      "a {} in a video game.", "art of the {}.", "a photo of the small {}."]
# scene-friendly templates (NUS has many scene/stuff concepts)
TSCENE = ["a photo of a {}.", "a photo of the {}.", "a photo containing {}.", "a photo with {} in it.",
          "a photo of a scene with {}.", "an image showing {}."]
@torch.no_grad()
def pooled_gda(feats, W, b, chunk=1024):
    """max_patches softmax(GDA/500), streamed (no full map in memory)."""
    W16, b16, out = W.cuda().half(), b.cuda().half(), []
    for s in range(0, feats.shape[0], chunk):
        x = torch.from_numpy(np.ascontiguousarray(feats[s:s + chunk])).cuda().half()
        out.append(F.softmax((x @ W16 + b16).float() / 500, -1).amax(1))
    return torch.cat(out)


SETS = {"single": ["a photo of a {}"], "t7": T7, "t80": T80, "scene": TSCENE}


@torch.no_grad()
def text_emb(model, names, templates):
    out = []
    for c in names:
        tok = vclip.tokenize([t.format(c) for t in templates]).cuda()
        f = F.normalize(model.encode_text(tok).float(), dim=-1).mean(0)
        out.append(F.normalize(f, dim=-1))
    return torch.stack(out)


def main(ds):
    model = vclip.load("ViT-B/16", device="cuda")[0].eval()
    names = classes_of(ds)
    sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
    cls_tr = torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_train.npy"))).cuda().float()
    cls_te = torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_test.npy"))).cuda().float()
    ytr, yte = label_matrix(f"{ds}_train").cuda(), label_matrix(f"{ds}_test").cuda()
    ftr, fte = load_feats("scclip", f"{ds}_train"), load_feats("scclip", f"{ds}_test")
    for name, tpl in SETS.items():
        path = os.path.join(CACHE, "text", f"{ds}_{name}.pt")
        if not os.path.exists(path):
            torch.save(text_emb(model, names, tpl).cpu(), path)
        text = torch.load(path).cuda()
        W, b = learn_pvcl(ftr, text, K=512, temperature=UPSTREAM_LEARN_TEMP[ds], valid=load_valid(f"{ds}_train"))
        row = []
        for f, cl, y in ((ftr, cls_tr, ytr), (fte, cls_te, yte)):
            pm = pooled_gda(f, W, b)
            c = cl @ text.T
            ev = lambda s: float(ap_per_class(s, y).nanmean())  # noqa: E731
            row.append((ev(pm), ev(c), ev(0.9 * sp(pm, 100) + 0.1 * sp(c, 40)), ev(0.9 * sp(pm, 200) + 0.1 * sp(c, 80))))
        print(f"{ds:6s} {name:7s} [train] patch={row[0][0]:6.2f} cls={row[0][1]:6.2f} PIAA(100,40)={row[0][2]:6.2f} (200,80)={row[0][3]:6.2f}"
              f" | [test] patch={row[1][0]:6.2f} cls={row[1][1]:6.2f} PIAA(100,40)={row[1][2]:6.2f} (200,80)={row[1][3]:6.2f}", flush=True)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        main(d)
