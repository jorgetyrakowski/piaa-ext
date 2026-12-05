"""Encoders. Vendored OpenAI CLIP (clip/) and SC-CLIP (scclip/, with our batch fix), plus open_clip models.

SC-CLIP's outlier repair originally reused the outliers of the first image of a batch for every image; our fix
(`visual.batch_fix = True`, the default) processes each image on its own. See reproduce/ for a patch for the
original repository.
"""
import torch
import torch.nn.functional as F

from . import clip as vclip
from . import scclip

PRETRAINED = {"EVA02-L-14": "merged2b_s4b_b131k", "ViT-SO400M-14-SigLIP2": "webli"}


def load_scclip(device="cuda", batch_fix=True):
    m, _ = scclip.load("ViT-B/16", device=device, jit=False)
    m.visual.batch_fix = batch_fix
    return m.eval()


@torch.no_grad()
def patch_features(model, x):
    """SC-CLIP ViT-B/16 -> [B, 196, 512] L2-normalised patch features."""
    return F.normalize(model.encode_image(x, return_all=True).float(), dim=-1)


def load_clip(name="ViT-B/16", device="cuda"):
    return vclip.load(name, device=device)[0].eval()


@torch.no_grad()
def text_features(model, classnames, templates, device="cuda"):
    """Mean of the normalised embeddings of every template, renormalised (one row per class)."""
    out = []
    for c in classnames:
        tok = vclip.tokenize([t.format(c) for t in templates]).to(device)
        f = F.normalize(model.encode_text(tok).float(), dim=-1).mean(0)
        out.append(F.normalize(f, dim=-1))
    return torch.stack(out)


# ---- vanilla CLIP [CLS] from SC-CLIP's own trunk (identical weights up to block 11): free crop-level [CLS]
def enable_shared_cls(model):
    """Register a hook on block 11 once per model."""
    v = model.visual
    if not getattr(v, "_cls_hook", None):
        v._cls_hook = v.transformer.resblocks[-2].register_forward_hook(lambda m, i, o: setattr(v, "_block11", o))
    return model


@torch.no_grad()
def shared_cls(model):
    """-> [B, 512] vanilla-CLIP [CLS] embedding of the immediately preceding encode_image call."""
    v = model.visual
    cls = v.ln_post(v.transformer.resblocks[-1](v._block11)[0]) @ v.proj
    v._block11 = None
    return cls
