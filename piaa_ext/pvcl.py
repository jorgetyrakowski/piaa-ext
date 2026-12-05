"""PIAA's patch-based visual classifier learning (PVCL), streamed over cached patch features.

Faithful port of PIAA's learn.py: Stage I keeps, per class, the K lowest-entropy patches whose text prediction is
that class; Stage II keeps the patches whose GDA confidence is at least mean + std; Stage III re-fits a
confidence-weighted GDA with trace shrinkage.
"""
import numpy as np
import torch
import torch.nn.functional as F

TEXT_TEMP = 60.0  # text softmax temperature of learn.py


def iter_chunks(feats, chunk, device, valid=None):
    """Yield (start, [b, P, D] float32 tensor) from an [N, P, D] fp16 memmap (unreadable images dropped)."""
    n = feats.shape[0]
    for s in range(0, n, chunk):
        x = torch.from_numpy(np.ascontiguousarray(feats[s:s + chunk])).to(device).float()
        if valid is not None:
            x = x[torch.from_numpy(valid[s:s + chunk]).to(device)]
        yield s, x


@torch.no_grad()
def param_estimation(vecs, labels, weights, initial_mean):
    """GDA of learn.py. vecs [M,D], labels [M], weights [M,C] (soft assignment), initial_mean [C,D] -> W [D,C], b, mus."""
    C, D = initial_mean.shape
    present = labels.unique()
    mus = initial_mean.clone()
    for c in present.tolist():
        m = labels == c
        w = weights[m, c].unsqueeze(1)
        mus[c] = (w * vecs[m]).sum(0) / w.sum()
    center = torch.cat([vecs[labels == c] - mus[c] for c in present.tolist()])
    cov = center.T.cov()
    cov_inv = D * torch.linalg.pinv((center.shape[0] - 1) * cov + cov.trace() * torch.eye(D, device=vecs.device))
    ps = torch.full((C,), 1.0 / C, device=vecs.device)
    W = mus @ cov_inv
    b = ps.log() - 0.5 * torch.einsum("cd,cd->c", W, mus)
    return W.T.contiguous(), b, mus


class Stage1Accumulator:
    """Stage I bank, fed with any [M, D] patch batches."""

    def __init__(self, text, K):
        self.text, self.K, C = text, K, text.shape[0]
        self.f, self.p, self.e = [None] * C, [None] * C, [None] * C

    @torch.no_grad()
    def update(self, x):
        logits = x @ self.text.T
        probs = F.softmax(logits * TEXT_TEMP, dim=-1)
        ent = -(probs * probs.clamp_min(1e-10).log()).sum(-1)
        pred = logits.argmax(-1)
        for c in pred.unique().tolist():
            m = pred == c
            f, p, e = x[m], probs[m], ent[m]
            if self.f[c] is not None:
                f, p, e = torch.cat([self.f[c], f]), torch.cat([self.p[c], p]), torch.cat([self.e[c], e])
            idx = torch.topk(e, min(self.K, e.shape[0]), largest=False).indices
            self.f[c], self.p[c], self.e[c] = f[idx], p[idx], e[idx]

    def bank(self):
        cls = [c for c in range(len(self.f)) if self.f[c] is not None]
        return F.normalize(torch.cat([self.f[c] for c in cls]), dim=-1), torch.cat([self.p[c] for c in cls])


@torch.no_grad()
def finish_pvcl(vecs, probs, text, temperature=100.0, return_info=False):
    """Stages II-III given a Stage-I bank (vecs [M,D] normalised, probs [M,C] text softmax)."""
    labels = probs.argmax(-1)
    W, b, _ = param_estimation(vecs, labels, probs, text)
    logits = vecs @ W + b
    q = F.softmax(logits * temperature, dim=-1)
    pred = logits.argmax(-1)
    keep = torch.zeros_like(pred, dtype=torch.bool)
    for c in pred.unique().tolist():
        m = pred == c
        qc = q[m, c]
        thr = qc.mean() + qc.std()  # NaN for a single patch -> dropped, as upstream
        keep[torch.where(m)[0][qc >= thr]] = True
    vecs2, q2 = vecs[keep], q[keep]
    labels2 = q2.argmax(-1)
    W, b, mus = param_estimation(vecs2, labels2, q2, text)
    if return_info:
        return W, b, dict(stage1=int(vecs.shape[0]), stage3=int(vecs2.shape[0]),
                          per_class=torch.bincount(labels2, minlength=text.shape[0]).tolist(), mus=mus)
    return W, b
