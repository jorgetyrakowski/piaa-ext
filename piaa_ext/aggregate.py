"""Prediction aggregation: upstream PAA + our variants operate on cached GDA logit maps.

Inputs (all torch, on any device):
  maps     [N, P, C]  GDA logits per patch
  cls_log  [N, C]     cosine( [CLS] , text )
"""
import torch
import torch.nn.functional as F

# Per-dataset temperatures hard-coded in PIAA/test.py (not reported in the paper)
UPSTREAM_TEST_TEMPS = {
    "voc07": dict(cls=80, patch=200), "voc12": dict(cls=80, patch=200),
    "coco": dict(cls=80, patch=400), "nus": dict(cls=10, patch=400),
}
GDA_TEMP = 500.0  # test.py:220 (divides)
ALPHA = 0.9


def patch_probs(maps, gda_temp=GDA_TEMP):
    return F.softmax(maps.float() / gda_temp, dim=-1)


def paa_upstream(maps, cls_log, cls_t, patch_t, alpha=ALPHA, gda_temp=GDA_TEMP):
    """S = alpha * softmax(Tp * max_i p_ic) + (1-alpha) * softmax(Tc * cls)."""
    pooled = patch_probs(maps, gda_temp).amax(dim=1)
    s_patch = F.softmax(pooled * patch_t, dim=-1)
    s_cls = F.softmax(cls_log.float() * cls_t, dim=-1)
    return alpha * s_patch + (1 - alpha) * s_cls, dict(s_patch=s_patch, s_cls=s_cls, pooled=pooled)


# ----------------------------------------------------------------------------------------------
# Our variants (Phase 4). Everything label-free: statistics come from the *unlabeled* train split.
# ----------------------------------------------------------------------------------------------

def pool(p, how="max", k=None, tau=None, gem_p=None):
    """p [N,P,C] patch scores -> [N,C]."""
    if how == "max":
        return p.amax(dim=1)
    if how == "topk":
        k = max(1, int(k))
        return p.topk(k, dim=1).values.mean(dim=1)
    if how == "lse":  # smooth max; tau -> 0 gives max, large tau ~ mean
        return tau * torch.logsumexp(p / tau, dim=1) - tau * torch.log(torch.tensor(float(p.shape[1])))
    if how == "gem":
        return p.clamp_min(1e-12).pow(gem_p).mean(dim=1).pow(1.0 / gem_p)
    raise ValueError(how)


def class_topk_pool(p, k_c):
    """Class-wise top-k mean; k_c [C] integer tensor (scale prior -> pooling window)."""
    srt = p.sort(dim=1, descending=True).values  # [N,P,C]
    cs = srt.cumsum(dim=1)
    idx = (k_c.long().clamp(1, p.shape[1]) - 1).view(1, 1, -1).expand(p.shape[0], 1, -1)
    return cs.gather(1, idx).squeeze(1) / k_c.float().clamp(1, p.shape[1]).view(1, -1)


class Stats:
    """Per-class statistics of the two branches on the unlabeled train split."""

    def __init__(self, patch_scores, cls_scores, scale=None):
        self.mu_p, self.sd_p = patch_scores.mean(0), patch_scores.std(0).clamp_min(1e-6)
        self.mu_c, self.sd_c = cls_scores.mean(0), cls_scores.std(0).clamp_min(1e-6)
        self.scale = scale  # [C] mean fraction of patches assigned to c in pseudo-positive images
        # dataset-level spread of each branch across classes (label-free) -> automatic temperatures
        self.sig_p = float(patch_scores.std(1).mean())
        self.sig_c = float(cls_scores.std(1).mean())
        self.sep_p = separability(patch_scores)
        self.sep_c = separability(cls_scores)


def separability(s, q=0.95):
    """Label-free reliability of a per-class score: gap between the top-(1-q) tail and the bulk,
    in units of the bulk std (a positive class should produce a well separated upper mode)."""
    hi = s.quantile(q, dim=0)
    bulk = s.clone()
    bulk[s >= hi] = float("nan")
    mu, sd = bulk.nanmean(0), torch.sqrt(((bulk - bulk.nanmean(0)) ** 2).nanmean(0)).clamp_min(1e-6)
    tail = torch.where(s >= hi, s, torch.full_like(s, float("nan"))).nanmean(0)
    return (tail - mu) / sd


def zfuse(s_patch, s_cls, st, alpha):
    """A1: z-score each branch with train statistics, then convex fusion (alpha scalar or [C])."""
    zp = (s_patch - st.mu_p) / st.sd_p
    zc = (s_cls - st.mu_c) / st.sd_c
    return alpha * zp + (1 - alpha) * zc
