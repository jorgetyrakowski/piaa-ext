"""Rows 3-14 component: the vanilla CLIP [CLS] from SC-CLIP's own trunk (drops PIAA's second encoder).

SC-CLIP and vanilla CLIP ViT-B/16 share bit-identical weights up to block 11 (SC-CLIP only changes block 12 and
adds post-hoc aggregation), so  vanilla [CLS] = ln_post(block12(block-11 tokens)[0]) @ proj.
Measured: cosine 1.00000 vs clip.load("ViT-B/16") on every test image; cost +2.9 GFLOPs per view instead of a
35.1-GFLOP CLIP pass (B0 69.9 -> 37.7 GFLOPs per image, -46%). The text side is shared too: test.py's [CLS]
text embeddings come out bit-identical from SC-CLIP's text tower (encoders.text_features).

The block-11 tokens are captured by a forward hook (works with the batch_fix.py patch and with piaa_ext's
in-tree fix); `shared_cls` must be called right after the `encode_image` call it belongs to.
"""
import torch


def enable(model):
    """Register the block-11 hook once per model."""
    v = model.visual
    if not getattr(v, "_cls_hook", None):
        v._cls_hook = v.transformer.resblocks[-2].register_forward_hook(lambda m, i, o: setattr(v, "_block11", o))
    return model


@torch.no_grad()
def shared_cls(model):
    """-> [B, 512] vanilla-CLIP [CLS] embedding of the immediately preceding encode_image call (consumed once)."""
    v = model.visual
    cls = v.ln_post(v.transformer.resblocks[-1](v._block11)[0]) @ v.proj
    v._block11 = None
    return cls
