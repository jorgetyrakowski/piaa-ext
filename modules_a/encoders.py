"""Encoder loading and upstream-exact text features (built on piaa_ext.backbones).

  load_scclip(fixed)  SC-CLIP ViT-B/16; fixed=True applies batch_fix.py (B0), False = upstream batch coupling
  load_clip()         vanilla CLIP ViT-B/16 (PIAA's [CLS] encoder; rows 0a-2 only, later rows use shared_cls.py)
  text_features       learn.py / test.py prompt ensemble ("a photo of a {}"): PVCL text fp32, [CLS] text fp16
"""
import torch

from piaa_ext.backbones import clip as vclip
from piaa_ext.backbones import scclip

from . import shared_cls
from .batch_fix import apply_batch_fix

TEMPLATES = ["a photo of a {}"]   # learn.py / test.py prompt_templates


def load_scclip(fixed=True, device="cuda:0"):
    m, _ = scclip.load("ViT-B/16", device=device, jit=False)
    m = m.eval()
    if fixed:
        apply_batch_fix(m)
    else:
        m.visual.batch_fix = False   # piaa_ext flag: upstream (batch-coupled) forward
    return shared_cls.enable(m)


def load_clip(device="cuda:0"):
    return vclip.load("ViT-B/16", device=device)[0].eval()


@torch.no_grad()
def text_features(model, classes, device="cuda:0"):
    """As learn.load_text_features / test.load_text_features (normalise per template, mean, normalise)."""
    out = []
    for c in classes:
        f = model.encode_text(scclip.tokenize([t.format(c) for t in TEMPLATES]).to(device))
        f = (f / f.norm(dim=-1, keepdim=True)).mean(0)
        out.append(f / f.norm())
    t = torch.stack(out)
    return t.float(), t
