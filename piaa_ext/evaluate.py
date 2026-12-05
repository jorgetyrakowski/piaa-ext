"""Evaluation: every choice made on training labels, test evaluated once; ladder, alone and leave-one-out.

Configuration axes (baseline value first), all read from the crop cache ($PIAA_CACHE/msf_final):
  text   patch text {single, scene, mix} x Stage-II T {authors', 100, 0.1} (PVCL bank only); [CLS] text
         {single, scene, desc, mix}
  views  view 0 only | 30 centre grid crops, aggregated as mean over scales of the per-scale max, or max
  full   off | + the 30 full-frame (squash) crops, combined with the centre branch by max or mean
  bank   PVCL | diverse bank on context-subtracted patches (beta 0 / 0.5)
  local  B/16 [CLS]: global | (global + max or mean over crop [CLS]) / 2
  ens    off | [CLS] ensemble with CLIP-L/14, EVA02-L/14, SigLIP2 (+ SigLIP2 local views)
  head   off | self-trained [CLS] head
  xi     off | k-NN propagation and / or global prototypes
  es     off | evidence scaling: S * (sum_c patch evidence)^gamma, at the end or before the cross-image step
Fusion temperatures are always re-chosen on train. Selection = coordinate ascent over the unlocked axes (two
sweeps) on the fused train mAP, then cross-image steps and evidence scaling.

Tables (results/final_report.json): ladder (axis groups unlocked one at a time, delta vs the previous row and vs
the baseline), alone (one group on the baseline), loo (one group reset to the baseline). Test scores of every row
are saved to $PIAA_CACHE/preds_final/<ds>.pt for the analyses.
"""
import itertools
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .cls_branch import HEAD_B, SV_NAMES, W4, cls_head, ext_cls, siglip_views
from .config import CACHE, RESULTS, UPSTREAM_LEARN_TEMP
from .crops import CHUNK, OUT as MSF, stage2_temps
from .cross_image import emb, knn, propagate, prototypes
from .data import label_matrix, load_feats, load_valid, valid_mask
from .metrics import ap_per_class, mAP
from .pvcl import iter_chunks
from .text import CLS_TEXTS, PATCH_TEXTS, texts

TPS, TCS = (50, 100, 200, 400, 800), (10, 20, 40, 80)
PRED = os.environ.get("PIAA_PRED", os.path.join(CACHE, "preds_final"))
GAMS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
GROUPS = ["text", "views", "full", "bank", "local", "ens", "head", "xi", "es"]
sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731


def mask(ds, s):
    return valid_mask(f"{ds}_{s}")


def scales(nv):
    """{grid size: slice of its crops} for crops ordered 1x1, 2x2, 3x3, ..."""
    out, k, g = {}, 0, 1
    while k < nv:
        out[g] = slice(k, k + g * g)
        k += g * g
        g += 1
    return out


def agg_patch(P, how):
    """[N, V, C] crop scores -> [N, C]: view 0, max over all crops, or mean over scales of the per-scale max."""
    if how == "view0":
        return P[:, 0]
    if how == "max_all":
        return P.amax(1)
    return torch.stack([P[:, s].amax(1) for s in scales(P.shape[1]).values()]).mean(0)


def boot(s, base, y, nb):
    """95% paired-bootstrap CI of mAP(s) - mAP(base) over test images."""
    torch.manual_seed(0)
    N, d = y.shape[0], []
    for _ in range(nb):
        i = torch.randint(0, N, (N,), device="cuda")
        d.append(float(ap_per_class(s[i], y[i]).nanmean() - ap_per_class(base[i], y[i]).nanmean()))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def agg_memmap(path, m, aggs, chunk=8192):
    """[N,30,C] fp16 memmap -> {agg: [N,C] fp16 on GPU}, read in chunks (RAM cap)."""
    a = np.load(path, mmap_mode="r")
    out = {g: [] for g in aggs}
    for st in range(0, a.shape[0], chunk):
        x = torch.from_numpy(np.ascontiguousarray(a[st:st + chunk])).cuda().float()
        for g in aggs:
            out[g].append(agg_patch(x, g).half())
    out = {g: torch.cat(t) for g, t in out.items()}
    return {g: (t[m.cuda()] if m is not None else t) for g, t in out.items()}


def cls_memmap(path, m, T, chunk=4096):
    """[N,30,512] fp16 [CLS] embeddings -> per text: global (view 0), max / mean over crops 1.. ([N,C] each)."""
    a = np.load(path, mmap_mode="r")
    out = {(t, r): [] for t in T for r in ("g", "max", "mean", "sum")}
    for st in range(0, a.shape[0], chunk):
        e = torch.from_numpy(np.ascontiguousarray(a[st:st + chunk])).cuda().float()
        for t, tt in T.items():
            c = e @ tt.T  # [n,30,C]
            out[(t, "g")].append(c[:, 0].half())
            out[(t, "max")].append(c[:, 1:].amax(1).half())
            out[(t, "mean")].append(c[:, 1:].mean(1).half())
            out[(t, "sum")].append(c.sum(1).half())  # for the full-frame mean (all 30 squash crops)
    out = {k: torch.cat(v) for k, v in out.items()}
    return {k: (v[m.cuda()] if m is not None else v) for k, v in out.items()}


class Data:
    """Everything one dataset needs, on GPU."""

    @torch.no_grad()
    def __init__(self, ds):
        t0 = time.time()
        self.ds = ds
        self.LTS = stage2_temps(ds)
        self.CT = texts(ds)
        heads = json.load(open(os.path.join(MSF, f"{ds}_test_centre", "DONE")))["heads"]
        self.Y, self.P, self.L, self.X, self.SV, self.Et = {}, {}, {}, {}, {}, {}
        for s in ("train", "test"):
            m = mask(ds, s)
            y = label_matrix(f"{ds}_{s}")
            self.Y[s] = (y[m] if m is not None else y).cuda()
            for n in ("centre", "squash"):
                dd = os.path.join(MSF, f"{ds}_{s}_{n}")
                for h in heads:
                    for g, t in agg_memmap(os.path.join(dd, f"pmax_{h}.npy"), m, ("view0", "mean_g", "max_all")).items():
                        self.P[(s, n, h, g)] = t
                for k, v in cls_memmap(os.path.join(dd, "cls_emb.npy"), m, self.CT).items():
                    self.L[(s, n) + k] = v
            self.X[s] = {"L14": ext_cls(ds, s, "L14"), "EVAL14": ext_cls(ds, s, "EVAL14")}
            cs = ext_cls(ds, s, "SIGLIP2")
            self.SV[s] = {"cached": cs, **siglip_views(ds, s, cs)}
            self.Et[s] = emb(ds, s, "SIGLIP2")
        E = self.Et
        self.nn_tr, self.nn_te = knn(E["train"], E["train"], loo=True), knn(E["test"], E["train"], loo=False)
        self.head = self.cls_head()
        print(f"{ds}: data loaded in {time.time() - t0:.0f}s", flush=True)

    @torch.no_grad()
    def cls_head(self):
        """Self-trained [CLS] head (single text, pseudo-labels from the baseline = view-0 PVCL bank at the authors'
        T + global [CLS]); train scores are 2-fold cross-fitted so that selection on train is not optimistic."""
        ds, Ta = self.ds, UPSTREAM_LEARN_TEMP[self.ds]
        text = self.CT["single"]
        f = {s: load_feats("scclip", f"{ds}_{s}") for s in self.Y}
        v = {s: load_valid(f"{ds}_{s}") for s in self.Y}
        mp, ce, cl = {}, {}, {}
        for s in self.Y:
            mp[s] = torch.cat([F.normalize(x.mean(1), dim=-1) for _, x in iter_chunks(f[s], CHUNK, "cuda", v[s])])
            c = torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_{s}.npy"))).cuda().float()
            m = mask(ds, s)
            c = c[m.cuda()] if m is not None else c
            ce[s], cl[s] = F.normalize(c, dim=-1), c @ text.T
        P0 = {s: self.P[(s, "centre", f"up_single_T{Ta:g}", "view0")].float() for s in self.Y}
        fuse = lambda s, k: 0.9 * sp(P0[s], k[0]) + 0.1 * sp(cl[s], k[1])  # noqa: E731
        k0 = max(itertools.product(TPS, TCS), key=lambda k: mAP(fuse("train", k), self.Y["train"]))
        S0 = {s: fuse(s, k0) for s in self.Y}
        z = {s: torch.cat([ce[s], mp[s]], 1) for s in self.Y}
        N, C = len(z["train"]), text.shape[0]
        n_c = torch.bincount(S0["train"].argmax(1), minlength=C)
        perm = torch.randperm(N, generator=torch.Generator().manual_seed(0)).cuda()
        folds = [perm[: N // 2], perm[N // 2:]]
        s_tr = torch.empty(N, C, device="cuda")
        for a, b in ((0, 1), (1, 0)):
            fa, fb = folds[a], folds[b]
            s_tr[fb] = cls_head(z["train"][fa], S0["train"][fa], torch.bincount(S0["train"][fa].argmax(1), minlength=C),
                                [z["train"][fb]], cl["train"][fa])[0]
        s_te = cls_head(z["train"], S0["train"], n_c, [z["test"]], cl["train"])[0]
        return {"train": s_tr, "test": s_te}

    # ------------------------------------------------------------------ branch builders
    def patch(self, c, s):
        g = c["agg"] if c["views"] == "c30" else "view0"
        h = f"up_{c['pt']}_T{c['lt']:g}" if c["bank"] == "up" else f"{c['bank']}_{c['pt']}"
        p = self.P[(s, "centre", h, g)].float()
        if c["full"] != "off":
            q = self.P[(s, "squash", h, g)].float()
            p = torch.maximum(p, q) if c["full"] == "max" else (p + q) / 2
        return p

    def b16(self, c, s):
        t = c["ct"]
        g = self.L[(s, "centre", t, "g")].float()
        if c["local"] != "g":
            loc = self.L[(s, "centre", t, c["local"])].float()
            if c["full"] != "off" and c["views"] == "c30":
                if c["local"] == "max":
                    loc = torch.maximum(loc, self.L[(s, "squash", t, "max")].float())
                else:
                    loc = (loc * 29 + self.L[(s, "squash", t, "sum")].float()) / 59
            g2 = (g + loc) / 2
        else:
            g2 = g
        if c["head"]:
            g2 = g2 + HEAD_B * (self.head[s] - g) / 2 if c["local"] != "g" else g2 + HEAD_B * (self.head[s] - g)
        return g2

    def fused(self, c, s, k):
        """k = (Tp, Tc) or (sv, w, Tp, Tc) when the ensemble is on."""
        p = self.patch(c, s)
        if c["ens"]:
            sv, w, Tp, Tc = k
            q = sum(wi * ci for wi, ci in zip(w, [self.b16(c, s), self.X[s]["L14"], self.X[s]["EVAL14"], self.SV[s][sv]]))
        else:
            Tp, Tc = k
            q = self.b16(c, s)
        return 0.9 * sp(p, Tp) + 0.1 * sp(q, Tc), p


def axis_options(D, unlocked):
    """Per axis, the allowed values (B0 value first)."""
    Ta = UPSTREAM_LEARN_TEMP[D.ds]
    o = {"pt": ["single"], "lt": [Ta], "ct": ["single"], "views": ["v0"], "agg": ["mean_g"], "full": ["off"],
         "bank": ["up"], "local": ["g"], "ens": [False], "head": [False]}
    if "text" in unlocked:
        o["pt"], o["lt"], o["ct"] = list(PATCH_TEXTS), list(D.LTS), list(CLS_TEXTS)
    if "views" in unlocked:
        o["views"], o["agg"] = ["v0", "c30"], ["mean_g", "max_all"]
    if "full" in unlocked:
        o["full"] = ["off", "max", "mean"]
    if "bank" in unlocked:
        o["bank"] = ["up", "fmb0", "fmb0.5"]
    if "local" in unlocked:
        o["local"] = ["g", "max", "mean"]
    if "ens" in unlocked:
        o["ens"] = [False, True]
    if "head" in unlocked:
        o["head"] = [False, True]
    return o


class Search:
    def __init__(self, D):
        self.D, self.memo = D, {}

    def core(self, c, kfix=None):
        """Best train mAP over fusion temps (and ensemble grid if on and kfix is None) -> (mAP, k)."""
        key = (tuple(sorted(c.items())), kfix)
        if key in self.memo:
            return self.memo[key]
        D, y = self.D, self.D.Y["train"]
        if c["ens"]:
            grid = itertools.product(SV_NAMES, W4, TPS, TCS) if kfix is None else \
                [(kfix[0], kfix[1], Tp, Tc) for Tp, Tc in itertools.product(TPS, TCS)]
        else:
            grid = itertools.product(TPS, TCS)
        p = D.patch(c, "train")
        q0 = D.b16(c, "train")
        best = (-1, None)
        for k in grid:
            if c["ens"]:
                sv, w, Tp, Tc = k
                q = sum(wi * ci for wi, ci in zip(w, [q0, D.X["train"]["L14"], D.X["train"]["EVAL14"], D.SV["train"][sv]]))
            else:
                Tp, Tc = k
                q = q0
            v = mAP(0.9 * sp(p, Tp) + 0.1 * sp(q, Tc), y)
            if v > best[0]:
                best = (v, k)
        self.memo[key] = best
        return best

    def select(self, unlocked, start):
        """Coordinate ascent over the unlocked core axes from `start`; ensemble grid re-tuned each sweep."""
        o = axis_options(self.D, unlocked)
        c = {a: (start[a] if start[a] in o[a] else o[a][0]) for a in o}
        best, k = self.core(c)
        for _ in range(2):
            moved = False
            for a in ("pt", "lt", "views", "agg", "full", "bank", "ct", "local", "ens", "head"):
                if len(o[a]) < 2:
                    continue
                for val in o[a]:
                    if val == c[a]:
                        continue
                    c2 = dict(c, **{a: val})
                    if a == "ens" or not c2["ens"]:
                        v, k2 = self.core(c2)
                    else:
                        v, k2 = self.core(c2, kfix=(k[0], k[1]))
                    if v > best + 1e-6:
                        best, c, k, moved = v, c2, k2, True
            if c["ens"]:
                best, k = self.core(c)
            if not moved:
                break
        return c, k, best

    def finish(self, c, k, xi, es):
        """Scores for both splits, then cross-image subsets and ES chosen on train."""
        D, Y = self.D, self.D.Y
        Z0, Ev = {}, {}
        for s in Y:
            Z0[s], p = D.fused(c, s, k)
            Ev[s] = p.sum(1, keepdim=True)

        def bc(Z, b, cc):
            if b:
                Z, _ = propagate(Z, D.nn_tr, D.nn_te, Y)
            if cc:
                Z, _ = prototypes(Z, D.Et, Y)
            return Z

        subs = {}
        for b, cc in (itertools.product((0, 1), repeat=2) if xi else [(0, 0)]):
            Z = bc(Z0, b, cc)
            subs[(b, cc)] = (mAP(Z["train"], Y["train"]), Z)
        kb = max(subs, key=lambda q: subs[q][0])
        best = (subs[kb][0], subs[kb][1], dict(B=kb[0], C=kb[1], ES="off", gamma=0.0))
        if es:
            for g in GAMS:
                Z = {s: subs[kb][1][s] * Ev[s] ** g for s in Y}
                tr = mAP(Z["train"], Y["train"])
                if tr > best[0]:
                    best = (tr, Z, dict(B=kb[0], C=kb[1], ES="end", gamma=g))
                if kb[0] or kb[1]:
                    Z = bc({s: Z0[s] * Ev[s] ** g for s in Y}, *kb)
                    tr = mAP(Z["train"], Y["train"])
                    if tr > best[0]:
                        best = (tr, Z, dict(B=kb[0], C=kb[1], ES="before", gamma=g))
        return best[1], best[2]

    def run(self, unlocked, start):
        c, k, _ = self.select(unlocked, start)
        Z, cf = self.finish(c, k, "xi" in unlocked, "es" in unlocked)
        cfg = dict(c, k=str(k), **cf)
        return Z, cfg, c


@torch.no_grad()
def run(ds, out=None):
    """Ladder, alone and leave-one-out for one dataset -> dict (partial results are written to `out` as they come)."""
    out = out or os.path.join(RESULTS, "final_report.json")
    D = Data(ds)
    S, Y = Search(D), D.Y
    y, nb = Y["test"], (1000 if Y["test"].shape[0] < 10000 else 200)
    b0c = {a: v[0] for a, v in axis_options(D, set()).items()}
    res, preds = {"ladder": {}, "alone": {}, "loo": {}}, {}

    def row(Z, cfg, ref=None, ref2=None):
        r = dict(train=mAP(Z["train"], Y["train"]), test=mAP(Z["test"], y), cfg={k: str(v) for k, v in cfg.items()})
        for name, R in (("prev", ref), ("b0", ref2)):
            if R is not None:
                r[f"d_{name}"] = r["test"] - mAP(R["test"], y)
                r[f"lo_{name}"], r[f"hi_{name}"] = boot(Z["test"], R["test"], y, nb)
        return r

    # ladder
    Zb0, cfb0, _ = S.run(set(), b0c)
    res["ladder"]["B0"] = row(Zb0, cfb0)
    preds["B0"] = Zb0["test"].half().cpu()
    print(f"{ds} B0 train {res['ladder']['B0']['train']:.2f} test {res['ladder']['B0']['test']:.2f}", flush=True)
    unl, prev, start = set(), Zb0, b0c
    for g in GROUPS:
        unl = unl | {g}
        Z, cfg, start = S.run(unl, start)
        res["ladder"][g] = row(Z, cfg, prev, Zb0)
        preds[f"ladder:{g}"] = Z["test"].half().cpu()
        r = res["ladder"][g]
        print(f"{ds} ladder +{g:6s} train {r['train']:.2f} test {r['test']:.2f} d_prev {r['d_prev']:+.2f} "
              f"[{r['lo_prev']:+.2f},{r['hi_prev']:+.2f}] d_b0 {r['d_b0']:+.2f}  {cfg}", flush=True)
        prev = Z
        save(out, ds, res)
    Zf, final_c = prev, start
    # alone on B0
    for g in GROUPS:
        Z, cfg, _ = S.run({g}, b0c)
        res["alone"][g] = row(Z, cfg, None, Zb0)
        preds[f"alone:{g}"] = Z["test"].half().cpu()
        r = res["alone"][g]
        print(f"{ds} alone +{g:6s} test {r['test']:.2f} d_b0 {r['d_b0']:+.2f} [{r['lo_b0']:+.2f},{r['hi_b0']:+.2f}]  {cfg}", flush=True)
    # leave-one-out from the final
    allg = set(GROUPS)
    for g in GROUPS:
        Z, cfg, _ = S.run(allg - {g}, final_c)
        res["loo"][g] = row(Z, cfg, Zf, None)
        preds[f"loo:{g}"] = Z["test"].half().cpu()
        r = res["loo"][g]
        print(f"{ds} loo   -{g:6s} test {r['test']:.2f} d_final {r['d_prev']:+.2f} [{r['lo_prev']:+.2f},{r['hi_prev']:+.2f}]", flush=True)
    os.makedirs(PRED, exist_ok=True)
    torch.save(dict(preds=preds, y=y.cpu()), os.path.join(PRED, f"{ds}.pt"))
    return res


def save(path, ds, res):
    allr = json.load(open(path)) if os.path.exists(path) else {}
    allr[ds] = res
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(allr, f, indent=1)


def evaluate(datasets, out=None):
    out = out or os.path.join(RESULTS, "final_report.json")
    for ds in datasets:
        save(out, ds, run(ds, out))
        torch.cuda.empty_cache()
