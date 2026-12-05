"""Text side: prompt sets and LLM class descriptions, embedded with CLIP ViT-B/16 (patch classifier and B/16 [CLS]).

  single  "a photo of a {}" (PIAA's prompt)
  scene   average over scene-friendly templates
  desc    average of three LLM-written visual descriptions per class (piaa_ext.descriptions)
  mix     normalised sum of single and desc
Embeddings are cached in $PIAA_CACHE/text/.
"""
import os

import torch
import torch.nn.functional as F

from .config import CACHE
from .data import classes_of
from .descriptions import D
from .encoders import load_clip, text_features, vclip

SINGLE = ["a photo of a {}"]
SCENE = ["a photo of a {}.", "a photo of the {}.", "a photo containing {}.", "a photo with {} in it.",
         "a photo of a scene with {}.", "an image showing {}."]
PATCH_TEXTS = ("single", "scene", "mix")          # text sets tried for the patch classifier
CLS_TEXTS = ("single", "scene", "desc", "mix")    # text sets tried for the B/16 [CLS] score


def text_set(ds, name):
    """single / scene prompt set -> [C, 512] on GPU (cached)."""
    p = os.path.join(CACHE, "text", f"{ds}_{name}.pt")
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        torch.save(text_features(load_clip(), classes_of(ds), {"single": SINGLE, "scene": SCENE}[name]).cpu(), p)
    return torch.load(p).cuda().float()


@torch.no_grad()
def _descriptions(ds):
    p = os.path.join(CACHE, "text", f"{ds}_desc.pt")
    if not os.path.exists(p):
        names = classes_of(ds)
        missing = [c for c in names if c not in D]
        assert not missing, missing
        m = load_clip()

        def embed(sentences):
            f = F.normalize(m.encode_text(vclip.tokenize(sentences).cuda()).float(), dim=-1)
            return F.normalize(f.mean(0), dim=-1)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        torch.save(dict(single=torch.stack([embed([f"a photo of a {c}"]) for c in names]).cpu(),
                        desc=torch.stack([embed(D[c]) for c in names]).cpu()), p)
    return {k: v.cuda().float() for k, v in torch.load(p).items()}


def texts(ds):
    """Every text set -> {name: [C, 512]}: single, scene, desc, mix."""
    d = _descriptions(ds)
    single = text_set(ds, "single")
    assert (d["single"] - single).abs().max() < 1e-5
    desc = F.normalize(d["desc"], dim=-1)
    return {"single": single, "scene": text_set(ds, "scene"), "desc": desc, "mix": F.normalize(single + d["desc"], dim=-1)}
