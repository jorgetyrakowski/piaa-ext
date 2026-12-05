"""PVCL (upstream learn.py) streamed over encoder batches, with per-patch source-image indices.

  Stage1          per class, the N_CAND lowest-entropy patches (softmax(60 cos(patch, text)), argmax = class),
                  exactly learn.py's ranking, for one feature transform (context_sub alpha); optional
                  background sample (4 random patches per image; used by dh_pvcl.scene_weights).
  fit_head        bank selection (diversity_cap.select) -> Stage-I GDA fit -> Stage II purification
                  (softmax(T logits) >= mean + std per predicted class) -> final GDA fit.
                  final="upstream": learn.param_estimation (rows 0a-5); "closed": the same estimator in closed
                  form (rows 6-14; equal up to float rounding).
"""
import numpy as np
import torch
import torch.nn.functional as F

from .context_sub import ctx_sub
from .diversity_cap import select

N_CAND, N_BG = 2048, 4


class Stage1:
    """Streaming Stage-I candidate pool for one context-subtraction strength alpha."""

    def __init__(self, text, alpha, need_bg=False, merge_every=20):
        self.text, self.alpha, self.need_bg, self.merge_every = text, alpha, need_bg, merge_every
        self.C = text.shape[0]
        self.cand, self.acc, self.nb, self.bg = [None] * self.C, [[] for _ in range(self.C)], 0, []
        self.gen = torch.Generator().manual_seed(0)

    @torch.no_grad()
    def update(self, patch, img_idx):
        """patch [B,N,D] raw SC-CLIP tokens of the centre 224 view; img_idx [B] global image indices."""
        f = F.normalize(ctx_sub(patch.float(), self.alpha), dim=-1)
        B, N, D = f.shape
        f = f.view(-1, D)
        logits = f @ self.text.T
        probs = F.softmax(logits * 60.0, dim=-1)
        ent = -(probs * probs.clamp_min(1e-10).log()).sum(-1)
        pred = logits.argmax(-1)
        img = img_idx.to(f.device).repeat_interleave(N)
        for c in pred.unique().tolist():
            m = pred == c
            self.acc[c].append((f[m], ent[m], probs[m], img[m]))
        self.nb += 1
        if self.nb % self.merge_every == 0:
            self._merge()
        if self.need_bg:
            pick = torch.randint(0, N, (B, N_BG), generator=self.gen) + torch.arange(B)[:, None] * N
            self.bg.append(f[pick.flatten().to(f.device)].half().cpu())

    def _merge(self):
        for c in range(self.C):
            if not self.acc[c]:
                continue
            new = tuple(torch.cat(t) for t in zip(*self.acc[c]))
            if self.cand[c] is not None:
                new = tuple(torch.cat([a, b]) for a, b in zip(self.cand[c], new))
            idx = torch.topk(new[1], min(N_CAND, len(new[1])), largest=False).indices   # ascending entropy
            self.cand[c] = tuple(t[idx] for t in new)
            self.acc[c] = []

    def pool(self):
        self._merge()
        return {c: dict(feat=v[0], ent=v[1], probs=v[2], img=v[3]) for c, v in enumerate(self.cand) if v is not None}

    def background(self):
        return torch.cat(self.bg) if self.bg else None


def param_estimation(image_features, banks, initial_mean):
    """Verbatim upstream learn.param_estimation (weighted class means, shrunk shared covariance, uniform prior)."""
    sorted_classes = sorted(banks.keys())
    device = image_features.device
    vecs = torch.cat([item[0].unsqueeze(0) for class_idx in sorted_classes for item in banks[class_idx]], dim=0).float()
    labels = torch.tensor([class_idx for class_idx in sorted_classes for _ in banks[class_idx]], device=device)
    cache_pro = torch.cat([item[2].unsqueeze(0) for class_idx in sorted_classes for item in banks[class_idx]], dim=0).float()
    mus = torch.cat([
        ((cache_pro[labels == i][:, i].unsqueeze(1) * vecs[labels == i]).sum(dim=0) /
         cache_pro[labels == i][:, i].sum()).unsqueeze(0)
        if i in banks.keys() else initial_mean[i].unsqueeze(0)
        for i in range(initial_mean.shape[0])
    ])
    center_vecs = torch.cat([vecs[labels == i] - mus[i].unsqueeze(0) for i in banks.keys()])
    cov_inv = center_vecs.shape[1] * torch.linalg.pinv((center_vecs.shape[0] - 1) * center_vecs.T.cov() + center_vecs.T.cov().trace() * torch.eye(center_vecs.shape[1], device=device))
    ps = torch.ones(initial_mean.shape[0], device=device) * 1. / initial_mean.shape[0]
    W = torch.einsum('nd, dc -> cn', mus, cov_inv)
    b = ps.log() - torch.einsum('nd, dc, nc -> n', mus, cov_inv, mus) / 2
    return W, b


def _banks(feats, probs):
    preds = probs.argmax(-1)
    return {p: [(fm, i, pm) for i, (fm, pm) in enumerate(zip(feats[preds == p], probs[preds == p]))]
            for p in preds.unique().tolist()}


def _closed_form(f, p, text):
    """param_estimation in closed form (same estimator; used by rows 6-14)."""
    C, D = text.shape
    lab = p.argmax(-1)
    mus = text.clone().float()
    for c in lab.unique().tolist():
        m = lab == c
        w = p[m, c]
        mus[c] = (w[:, None] * f[m]).sum(0) / w.sum()
    R = f - mus[lab]
    S = R.T.cov()
    ci = torch.linalg.pinv(((len(R) - 1) * S + torch.trace(S) * torch.eye(D, device=f.device)) / D)
    return ci @ mus.T, np.log(1.0 / C) - 0.5 * ((mus @ ci) * mus).sum(-1)


@torch.no_grad()
def fit_head(pool, text, T, cap=None, final="upstream"):
    """-> dict(W [D,C], b [C]) of one PVCL head."""
    sel = select(pool, cap)
    classes = sorted(sel)
    feats = F.normalize(torch.cat([pool[c]["feat"][sel[c]] for c in classes]), dim=-1)
    probs = torch.cat([pool[c]["probs"][sel[c]] for c in classes])
    W1, b1 = param_estimation(feats, _banks(feats, probs), text)                       # Stage I fit
    lg = feats @ W1 + b1                                                               # Stage II purification
    pg, pdg = F.softmax(lg * T, dim=-1), lg.argmax(-1)
    keep = torch.zeros(len(feats), dtype=torch.bool, device=feats.device)
    for c in pdg.unique().tolist():
        m = torch.where(pdg == c)[0]
        q = pg[m, c]
        keep[m[q >= q.mean() + q.std()]] = True
    order = torch.cat([torch.where((pdg == c) & keep)[0] for c in sorted(pdg[keep].unique().tolist())])
    f2, p2 = F.normalize(feats[order], dim=-1), pg[order]
    W, b = param_estimation(f2, _banks(f2, p2), text) if final == "upstream" else _closed_form(f2, p2, text)
    return dict(W=W, b=b)
