"""Row 4 component: DH-PVCL (dual-hypothesis PVCL) = two PVCL heads on the same patch tokens, late-fused.

  raw head   alpha = 0,   diversity_cap.select(cap = 2)       (bank-diversity hypothesis)
  ctx head   alpha = 0.5, upstream bank (no cap)              (context hypothesis, context_sub.py)
Each head's GDA patch probabilities (softmax(logits / 500), test.py) are fused before PAA's cross-class softmax:
  combine="max_sum"  per head max over patches, then a per-class weighted sum (rows 4-5; "scene" weights)
  combine="sum_max"  equal-weight mean of the patch maps, then max over patches (rows 6-14)
Both heads come from ONE encoder pass (the second head is one extra 512 x C matmul, ~0.02 GFLOPs).
Merging both fixes into a single bank works much worse (COCO +0.39 vs +1.40): the hypotheses must stay separate.

Scene-ness weights (rows 4-5; equal weights match them within +-0.03, rows 6-14 use equal):
  s_c = cos(mean of class c's raw Stage-I candidates, dataset-mean background patch); w_raw_c = 0.25 + 0.5 *
  minmax(s_c); the ctx head gets 1 - w_raw_c (scene-like classes lean on the raw head: context IS the evidence).
"""
import torch
import torch.nn.functional as F

from .context_sub import ctx_sub

GDA_TEMP = 500
RAW, CTX = (0.0, 2), (0.5, None)          # (alpha, cap)
HEADS = (RAW, CTX)


def scene_weights(raw_pool, background, C):
    g = F.normalize(background.float().mean(0), dim=0).to(next(iter(raw_pool.values()))["feat"].device)
    sc = torch.full((C,), float("nan"), device=g.device)
    for c, v in raw_pool.items():
        sc[c] = F.normalize(v["feat"][:512].float().mean(0), dim=0) @ g
    sc = torch.nan_to_num(sc, nan=float(sc.nanmean()))
    return 0.25 + 0.5 * (sc - sc.min()) / (sc.max() - sc.min()).clamp_min(1e-6)


@torch.no_grad()
def patch_probs(patch, head, alpha):
    """[B,N,D] raw tokens -> [B,N,C] GDA patch probabilities of one head (test.py: softmax(logits / 500))."""
    f = ctx_sub(patch, alpha)
    f = f / f.norm(dim=-1, keepdim=True)
    B, N, D = f.shape
    with torch.autocast("cuda", dtype=torch.float16):
        gl = (f.view(-1, D) @ head["W"] + head["b"]).float().view(B, N, -1)
    gl = gl - gl.max(-1, keepdim=True)[0]
    gp = torch.exp(gl / GDA_TEMP)
    return gp / gp.sum(-1, keepdim=True)


def combine(maps, alphas, mode, w_raw=None):
    """maps: per-head [B,N,C] patch probabilities -> pooled evidence [B,C]."""
    if mode == "sum_max" or len(maps) == 1:
        return (sum(maps) / len(maps)).max(1)[0]
    pooled = [m.max(1)[0] for m in maps]
    if w_raw is None:
        return sum(pooled) / len(pooled)
    raw = [i for i, a in enumerate(alphas) if a == 0.0]
    oth = [i for i in range(len(pooled)) if i not in raw]
    return sum(w_raw / len(raw) * pooled[i] for i in raw) + sum((1 - w_raw) / len(oth) * pooled[i] for i in oth)
