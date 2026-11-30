"""Row 1 component: diversity-capped PVCL Stage-I bank.

Upstream Stage I takes, per class, the 512 lowest-entropy patches over the unlabeled train set. They come from
very few images (median ~11 per class): large canonical instances, many neighbouring patches each.
The cap keeps the same entropy ranking but at most `cap` patches per source image, so the bank covers ~28
images and smaller instances. Changes only *which* patches enter the bank (no extra compute).
cap = 4 alone: -0.07 / -0.01 / +0.85 / +0.37; cap = 2 is the raw head of DH-PVCL (picked on the COCO hold-out).
"""
import torch


def select(pool, cap, k=512):
    """pool[c] sorted by ascending entropy, with per-candidate source-image index pool[c]["img"]
    -> {class: candidate indices}: the first k, at most `cap` per image (cap=None: upstream, no cap)."""
    out = {}
    for c, v in pool.items():
        if cap is None:
            out[c] = torch.arange(min(k, len(v["ent"])), device=v["ent"].device)
            continue
        seen, idx = {}, []
        for i, im in enumerate(v["img"].tolist()):
            if seen.get(im, 0) < cap:
                seen[im] = seen.get(im, 0) + 1
                idx.append(i)
                if len(idx) == k:
                    break
        out[c] = torch.tensor(idx, device=v["ent"].device)
    return out
