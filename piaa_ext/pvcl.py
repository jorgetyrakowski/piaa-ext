"""PVCL (Patch-based Visual Classifier Learning) on cached patch features.

Faithful port of PIAA/learn.py (Stage I entropy-guided bank, Stage II mean+std purification,
Stage III confidence-weighted GDA with trace shrinkage), but streaming over a memmap so
150k-image splits fit in 15 GB RAM.
"""
import numpy as np
import torch
import torch.nn.functional as F

TEXT_TEMP = 60.0  # learn.py:189


def iter_chunks(feats, chunk, device, valid=None):
    """Yield (start, [b, P, D] float32 cuda tensor) from an [N, P, D] fp16 memmap."""
    n = feats.shape[0]
    for s in range(0, n, chunk):
        x = torch.from_numpy(np.ascontiguousarray(feats[s:s + chunk])).to(device).float()
        if valid is not None:
            v = torch.from_numpy(valid[s:s + chunk]).to(device)
            x = x[v]  # drop unreadable images (only matters for NUS mirror gaps)
        yield s, x


@torch.no_grad()
def param_estimation(vecs, labels, weights, initial_mean):
    """learn.py:param_estimation. vecs [M,D], labels [M], weights [M,C] (soft assignment), initial_mean [C,D]."""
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
    W = mus @ cov_inv  # [C, D]; upstream stores the transpose [D, C]
    b = ps.log() - 0.5 * torch.einsum("cd,cd->c", W, mus)
    return W.T.contiguous(), b, mus


@torch.no_grad()
def stage1_bank(feats, text, K, chunk=1024, device="cuda", valid=None):
    """Per class keep the K lowest-entropy patches among patches whose text argmax is that class."""
    C = text.shape[0]
    bank_f = [None] * C
    bank_p = [None] * C
    bank_e = [None] * C
    for _, x in iter_chunks(feats, chunk, device, valid):
        x = x.reshape(-1, x.shape[-1])
        logits = x @ text.T
        probs = F.softmax(logits * TEXT_TEMP, dim=-1)
        ent = -(probs * probs.clamp_min(1e-10).log()).sum(-1)
        pred = logits.argmax(-1)
        for c in pred.unique().tolist():
            m = pred == c
            f, p, e = x[m], probs[m], ent[m]
            if bank_f[c] is not None:
                f, p, e = torch.cat([bank_f[c], f]), torch.cat([bank_p[c], p]), torch.cat([bank_e[c], e])
            k = min(K, e.shape[0])
            idx = torch.topk(e, k, largest=False).indices
            bank_f[c], bank_p[c], bank_e[c] = f[idx], p[idx], e[idx]
    cls = [c for c in range(C) if bank_f[c] is not None]
    vecs = F.normalize(torch.cat([bank_f[c] for c in cls]), dim=-1)
    probs = torch.cat([bank_p[c] for c in cls])
    return vecs, probs


class Stage1Accumulator:
    """Streaming version of stage1_bank: feed any [M,D] patch batches (e.g. multi-scale crops)."""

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
def learn_pvcl(feats, text, K=512, temperature=100.0, chunk=1024, device="cuda", valid=None, return_info=False):
    """Returns GDA classifier (W [D,C], b [C]) exactly as PIAA/learn.py."""
    text = text.to(device).float()
    # Stage I
    vecs, probs = stage1_bank(feats, text, K, chunk, device, valid)
    return finish_pvcl(vecs, probs, text, temperature, return_info)


@torch.no_grad()
def finish_pvcl(vecs, probs, text, temperature=100.0, return_info=False):
    """Stages II-III given a Stage-I bank (vecs [M,D] normalised, probs [M,C] text softmax)."""
    labels = probs.argmax(-1)
    W, b, _ = param_estimation(vecs, labels, probs, text)
    # Stage II: vision-driven purification
    logits = vecs @ W + b
    q = F.softmax(logits * temperature, dim=-1)
    pred = logits.argmax(-1)
    keep = torch.zeros_like(pred, dtype=torch.bool)
    for c in pred.unique().tolist():
        m = pred == c
        qc = q[m, c]
        thr = qc.mean() + qc.std()  # NaN for a single patch -> dropped, as upstream
        keep[torch.where(m)[0][qc >= thr]] = True
    # Stage III: re-estimate (upstream orders the purified bank by class; order does not matter here)
    vecs2, q2 = vecs[keep], q[keep]
    labels2 = q2.argmax(-1)
    W, b, mus = param_estimation(vecs2, labels2, q2, text)
    if return_info:
        return W, b, dict(stage1=int(vecs.shape[0]), stage3=int(vecs2.shape[0]),
                          per_class=torch.bincount(labels2, minlength=text.shape[0]).tolist(), mus=mus)
    return W, b


@torch.no_grad()
def gda_logit_maps(feats, W, b, chunk=1024, device="cuda", out=None):
    """GDA logits for every patch: [N, P, C] (fp16 numpy array or memmap `out`)."""
    N, P, _ = feats.shape
    C = W.shape[1]
    if out is None:
        out = np.empty((N, P, C), dtype=np.float16)
    W16, b16 = W.to(device).half(), b.to(device).half()
    for s, x in iter_chunks(feats, chunk, device):
        # test.py runs the adapter under fp16 autocast
        out[s:s + x.shape[0]] = (x.half() @ W16 + b16).float().cpu().numpy()
    return out
