"""Phase 4: adaptive aggregation experiments on cached GDA maps.

For a dataset: learn (or load) PVCL, build GDA logit maps for train+test, compute label-free
train statistics, then evaluate many aggregation variants on train (selection) and test (report).

  python -m piaa_ext.exp_agg --dataset voc07 --backbone scclip
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import aggregate as agg
from .datasets import label_matrix
from .metrics import ap_per_class
from .run import RESULTS, UPSTREAM_LEARN_TEMP, cls_logits, get_classifier, get_maps, git_hash, load_valid

DEV = "cuda"


@torch.no_grad()
def patch_summaries(maps, gda_temp=agg.GDA_TEMP, chunk=512, ks=(1, 2, 4, 8, 16), taus=(0.02, 0.05)):
    """One pass over [N,P,C] maps -> dict of pooled [N,C] scores + patch-assignment fractions."""
    out = {}
    N = maps.shape[0]
    for s in range(0, N, chunk):
        m = torch.from_numpy(np.ascontiguousarray(maps[s:s + chunk])).to(DEV).float()
        p = F.softmax(m / gda_temp, dim=-1)  # [b,P,C]
        res = {f"top{k}": agg.pool(p, "topk", k=k) for k in ks}
        res["max"] = res.pop("top1")
        res["mean"] = p.mean(1)
        for t in taus:
            res[f"lse{t:g}"] = agg.pool(p, "lse", tau=t)
        res["frac"] = F.one_hot(m.argmax(-1), m.shape[-1]).float().mean(1)  # share of patches won by c
        res["sorted"] = p.sort(dim=1, descending=True).values[:, :32].half()  # for class-wise top-k
        for k, v in res.items():
            out.setdefault(k, []).append(v.cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def scale_prior(pooled, frac, q=0.95):
    """Mean share of patches assigned to c over pseudo-positive train images (top 5% by pooled score)."""
    thr = pooled.quantile(q, dim=0)
    pos = pooled >= thr
    return (frac * pos).sum(0) / pos.sum(0).clamp_min(1)


def class_topk(sorted_top, k_c):
    cs = sorted_top.float().cumsum(1)
    k = k_c.long().clamp(1, sorted_top.shape[1])
    return cs.gather(1, (k - 1).view(1, 1, -1).expand(cs.shape[0], 1, -1)).squeeze(1) / k.float()


def variants(S, cls_log, st, ds):
    """Yield (name, scores[N,C]). S: patch summaries of the split; st: train Stats (max pooling)."""
    t = agg.UPSTREAM_TEST_TEMPS[ds]
    pooled = S["max"]
    sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
    # --- references
    yield "U: upstream PAA (per-dataset temps)", 0.9 * sp(pooled, t["patch"]) + 0.1 * sp(cls_log, t["cls"])
    yield "U1: upstream PAA, single config (VOC temps)", 0.9 * sp(pooled, 200) + 0.1 * sp(cls_log, 80)
    yield "patch only (max)", pooled
    yield "cls only", cls_log
    # --- A0: automatic temperatures T_b = kappa_b / sigma_b (sigma_b = mean cross-class std on unlabeled train)
    for kp in (0.25, 0.5, 1.0):
        for kc in (0.5, 1.0, 2.0):
            Tp, Tc = kp / st.sig_p, kc / st.sig_c
            yield f"A0 autoT kp={kp} kc={kc} a=0.9", 0.9 * sp(pooled, Tp) + 0.1 * sp(cls_log, Tc)
    Tp, Tc = 0.5 / st.sig_p, 1.0 / st.sig_c
    Pp, Pc = sp(pooled, Tp), sp(cls_log, Tc)
    for a in (0.5, 0.7, 0.8):
        yield f"A0 autoT(0.5,1) a={a}", a * Pp + (1 - a) * Pc
    for a in (0.5, 0.7, 0.9):
        yield f"A0 autoT(0.5,1) log-fuse a={a}", a * Pp.log() + (1 - a) * Pc.log()
    # class-adaptive alpha on top of auto temperatures
    sc_ = st.scale.clamp(1e-3, 1)
    r_ = (sc_.log() - sc_.log().min()) / (sc_.log().max() - sc_.log().min() + 1e-6)
    for lo, hi in ((0.7, 0.95), (0.8, 0.95), (0.6, 0.9)):
        a_c = hi - (hi - lo) * r_
        yield f"A0+A2 autoT(0.5,1) a_c=scale[{lo},{hi}]", a_c * Pp + (1 - a_c) * Pc
    rel_p, rel_c = st.sep_p.clamp_min(0), st.sep_c.clamp_min(0)
    a_sep = (rel_p / (rel_p + rel_c + 1e-6)).clamp(0.5, 0.95)
    yield "A0+A2 autoT(0.5,1) a_c=sep", a_sep * Pp + (1 - a_sep) * Pc
    # --- A1: train-statistics calibration, no temperatures
    for a in (0.5, 0.6, 0.7, 0.8, 0.9):
        yield f"A1 z-fuse a={a}", agg.zfuse(pooled, cls_log, st, a)
    # --- A2: class-adaptive alpha (label-free)
    rel_p, rel_c = st.sep_p.clamp_min(0), st.sep_c.clamp_min(0)
    a_sep = rel_p / (rel_p + rel_c + 1e-6)
    yield "A2 z-fuse a_c=sep", agg.zfuse(pooled, cls_log, st, a_sep)
    a_sep2 = (rel_p ** 2) / (rel_p ** 2 + rel_c ** 2 + 1e-6)
    yield "A2 z-fuse a_c=sep^2", agg.zfuse(pooled, cls_log, st, a_sep2)
    sc = st.scale.clamp(1e-3, 1)
    for lo, hi in ((0.5, 0.95), (0.6, 0.9)):
        r = (sc.log() - sc.log().min()) / (sc.log().max() - sc.log().min() + 1e-6)  # 0 small .. 1 large
        a_sc = hi - (hi - lo) * r
        yield f"A2 z-fuse a_c=scale[{lo},{hi}]", agg.zfuse(pooled, cls_log, st, a_sc)
    # --- A3: image-and-class adaptive: trust CLS more when the class map is spatially spread
    spread = (S["top8"] / S["max"].clamp_min(1e-6)).clamp(0, 1)  # ~1: many patches as strong as the peak
    for g in (0.3, 0.5):
        a_ic = 0.9 - g * spread
        yield f"A3 z-fuse a_ic=0.9-{g}*spread", agg.zfuse(pooled, cls_log, st, a_ic)
    # --- A4: pooling variants (with z-fuse a=0.8 and with upstream-style softmax)
    for name in [k for k in S if k.startswith(("top", "lse", "mean"))]:
        st_k = st.alt[name]
        yield f"A4 pool={name} z-fuse a=0.8", agg.zfuse(S[name], cls_log, st_k, 0.8)
    k_c = (st.scale * 196).round().clamp(1, 32)
    yield "A4 class-topk(k=scale*196) z-fuse a=0.8", agg.zfuse(class_topk(S["sorted"], k_c), cls_log, st.alt["ctopk"], 0.8)
    # per-image softmax normalisation on top of z-scores (keeps the upstream 'competition' between classes)
    for a in (0.7, 0.8):
        z = agg.zfuse(pooled, cls_log, st, a)
        for T in (1.0, 2.0):
            yield f"A1+imgsoftmax a={a} T={T}", sp(z, T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--backbone", default="scclip")
    ap.add_argument("--K", type=int, default=512)
    ap.add_argument("--learn-temp", type=float)
    a = ap.parse_args()
    ds, tag = a.dataset, a.backbone
    lt = a.learn_temp if a.learn_temp is not None else UPSTREAM_LEARN_TEMP[ds]
    clf = get_classifier(ds, tag, a.K, lt)
    name = f"K{a.K}_T{lt:g}"
    t0 = time.time()
    data = {}
    for split in ("train", "test"):
        sp_ = f"{ds}_{split}"
        maps = get_maps(ds, tag, sp_, name, clf["W"], clf["b"])
        S = patch_summaries(maps)
        cl = cls_logits(ds, sp_).cpu()
        y = label_matrix(sp_)
        v = load_valid(sp_)
        if v is not None and not v.all():
            vt = torch.from_numpy(v)
            S = {k: x[vt] for k, x in S.items()}
            cl, y = cl[vt], y[vt]
        data[split] = (S, cl, y)
    S_tr, cl_tr, _ = data["train"]
    st = agg.Stats(S_tr["max"], cl_tr, scale_prior(S_tr["max"], S_tr["frac"]))
    st.alt = {k: agg.Stats(S_tr[k], cl_tr) for k in S_tr if k.startswith(("top", "lse", "mean"))}
    k_c = (st.scale * 196).round().clamp(1, 32)
    st.alt["ctopk"] = agg.Stats(class_topk(S_tr["sorted"], k_c), cl_tr)
    print(f"[{ds}] maps+stats in {time.time() - t0:.1f}s")

    res = {}
    for split in ("train", "test"):
        S, cl, y = data[split]
        for vname, sc in variants(S, cl, st, ds):
            ap_c = ap_per_class(sc, y)
            res.setdefault(vname, {})[split] = float(ap_c.nanmean())
            if split == "test":
                res[vname]["ap_test"] = [round(x, 2) for x in ap_c.tolist()]
    for vname, r in res.items():
        print(f"{ds:6s} {vname:48s} train(sel)={r['train']:6.2f}  test={r['test']:6.2f}")
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"agg_{ds}_{tag}_{name}.json"), "w") as f:
        json.dump(dict(dataset=ds, backbone=tag, clf=name, git=git_hash(), scale=st.scale.tolist(),
                       sep_p=st.sep_p.tolist(), sep_c=st.sep_c.tolist(), results=res), f)


if __name__ == "__main__":
    main()
