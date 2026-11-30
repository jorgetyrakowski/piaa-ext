"""N5 PVCL++ variants on cached single-scale SC-CLIP features (all label-free; temps chosen on train):
  base   : PVCL (Stage I-III) as upstream
  bg     : + background class estimated from the highest-entropy patches (its column is dropped after the softmax)
  mp2    : 2 prototypes per class (k-means inside each class's Stage-I bank), shared covariance, logsumexp over prototypes
  tprior : class means shrunk towards the text embedding: mu = (n*mu_vis + tau*t)/(n + tau), tau = 0.25*n
  python -m explore.pvcl_pp voc07 coco"""
import itertools, os, sys
import numpy as np, torch, torch.nn.functional as F
from piaa_ext.datasets import label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.pvcl import TEXT_TEMP, finish_pvcl, iter_chunks, param_estimation, stage1_bank
from piaa_ext.run import load_feats, load_valid

LT = {"voc07": 100.0, "coco": 0.1, "voc12": 100.0, "nus": 100.0}
sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731


@torch.no_grad()
def high_entropy_bank(feats, text, K, valid):
    best_f, best_e = None, None
    for _, x in iter_chunks(feats, 1024, "cuda", valid):
        x = x.reshape(-1, x.shape[-1])
        p = F.softmax(x @ text.T * TEXT_TEMP, -1)
        e = -(p * p.clamp_min(1e-10).log()).sum(-1)
        if best_f is not None:
            x, e = torch.cat([best_f, x]), torch.cat([best_e, e])
        idx = e.topk(min(K, e.shape[0])).indices
        best_f, best_e = x[idx], e[idx]
    return F.normalize(best_f, dim=-1)


def gda_from_means(mus, vecs, labels):
    D = vecs.shape[1]
    center = vecs - mus[labels]
    cov = center.T.cov()
    cov_inv = D * torch.linalg.pinv((center.shape[0] - 1) * cov + cov.trace() * torch.eye(D, device=vecs.device))
    W = mus @ cov_inv
    b = -0.5 * (W * mus).sum(-1)
    return W.T.contiguous(), b


@torch.no_grad()
def pooled(feats, W, b, ncls, reduce=None, chunk=512):
    W16, b16, out = W.cuda().half(), b.cuda().half(), []
    for s in range(0, feats.shape[0], chunk):
        x = torch.from_numpy(np.ascontiguousarray(feats[s:s + chunk])).cuda().half()
        lg = (x @ W16 + b16).float()
        if reduce is not None:
            lg = reduce(lg)
        out.append(F.softmax(lg / 500, -1)[..., :ncls].amax(1))
    return torch.cat(out)


def main(ds):
    text = torch.load(f"{CACHE}/text/{ds}.pt").cuda().float()
    C = text.shape[0]
    f = {s: load_feats("scclip", f"{ds}_{s}") for s in ("train", "test")}
    v = {s: load_valid(f"{ds}_{s}") for s in ("train", "test")}
    cl = {s: torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_{s}.npy"))).cuda().float() @ text.T for s in f}
    y = {s: label_matrix(f"{ds}_{s}").cuda() for s in f}
    vecs, probs = stage1_bank(f["train"], text, 512, valid=v["train"])
    labels = probs.argmax(-1)
    variants = {}
    W, b = finish_pvcl(vecs, probs, text, LT[ds])
    variants["base"] = (W, b, None)
    # background class
    bgv = high_entropy_bank(f["train"], text, 2048, v["train"])
    mus = torch.stack([(probs[labels == c, c:c + 1] * vecs[labels == c]).sum(0) / probs[labels == c, c].sum()
                       if (labels == c).any() else text[c] for c in range(C)] + [bgv.mean(0)])
    allv = torch.cat([vecs, bgv])
    alll = torch.cat([labels, torch.full((bgv.shape[0],), C, device="cuda")])
    variants["bg"] = gda_from_means(mus, allv, alll) + (None,)
    # text prior on the means
    n = torch.bincount(labels, minlength=C).float()
    mu_vis = mus[:C]
    tau = 0.25 * n
    mu_tp = (n[:, None] * mu_vis + tau[:, None] * text) / (n + tau).clamp_min(1)[:, None]
    variants["tprior"] = gda_from_means(mu_tp, vecs, labels) + (None,)
    # 2 prototypes per class (k-means, 10 iters)
    protos, plab = [], torch.empty_like(labels)
    for c in range(C):
        idx = torch.where(labels == c)[0]
        if len(idx) < 4:
            protos += [text[c], text[c]]
            plab[idx] = 2 * c
            continue
        X = vecs[idx]
        cen = X[torch.randperm(len(idx), generator=torch.Generator(device="cpu").manual_seed(c))[:2].cuda()]
        for _ in range(10):
            a = (X @ cen.T).argmax(1)
            cen = torch.stack([X[a == m].mean(0) if (a == m).any() else cen[m] for m in range(2)])
        protos += [cen[0], cen[1]]
        plab[idx] = 2 * c + a
    Wm, bm = gda_from_means(torch.stack(protos), vecs, plab)
    variants["mp2"] = (Wm, bm, lambda lg: torch.logsumexp(lg.view(*lg.shape[:-1], C, 2), -1))
    for name, (W, b, red) in variants.items():
        R = {}
        for s in ("train", "test"):
            pm, c, yy = pooled(f[s], W, b, C, red), cl[s], y[s]
            if v[s] is not None and not v[s].all():
                m = torch.from_numpy(v[s]).cuda()
                pm, c, yy = pm[m], c[m], yy[m]
            R[(s, "patch")] = float(ap_per_class(pm, yy).nanmean())
            for Tp, Tc in itertools.product((50, 100, 200, 400, 800), (10, 20, 40, 80)):
                R[(s, Tp, Tc)] = float(ap_per_class(0.9 * sp(pm, Tp) + 0.1 * sp(c, Tc), yy).nanmean())
        k = max(itertools.product((50, 100, 200, 400, 800), (10, 20, 40, 80)), key=lambda t: R[("train",) + t])
        print(f"{ds:6s} {name:7s} PIAA train={R[('train',) + k]:.2f} test={R[('test',) + k]:.2f} temps={k} | patch-only test={R[('test', 'patch')]:.2f}", flush=True)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        main(d)
