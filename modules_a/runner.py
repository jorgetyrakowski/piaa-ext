"""Shared runner for the row modules (modules_a/rows/r*.py): raw images -> PVCL heads -> views -> PAA -> mAP.

Every row is a SPEC (a dict, see rows/__init__.py) that composes the components of this package. All requested
rows of one dataset share one encoder pass over the train split (per encoder kind) and one multi-view pass over
the test split; each row only reads the views it uses, and its test GFLOPs per image count exactly those
encoder calls (torch.utils.flop_counter; [CLS] blocks only where the row uses them; B0 = 69.9).
No feature cache. Outputs: results/modules_a/runs.jsonl (one line per row: mAP, GFLOPs, CI vs B0, expected)
and results/modules_a/preds/<dataset>_<row>.pt.

Usage: python -u -m modules_a.runner --dataset coco [--rows 0,4,14]     (default: all rows)
"""
import argparse
import collections
import json
import os
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

from piaa_ext.aggregate import UPSTREAM_TEST_TEMPS
from piaa_ext.datasets import ROOT, ImageList, classes_of, label_matrix
from piaa_ext.metrics import mAP
from piaa_ext.run import UPSTREAM_LEARN_TEMP

from . import dh_pvcl, encoders, fusion, pvcl, shared_cls, views
from .rows import ROWS

DEVICE = "cuda:0"
B0_GFLOPS = 69.9
CHUNK = 128          # max images per encoder call (the fixed encoder is batch-independent, so chunking is exact)
OUT = os.path.join(ROOT, "results", "modules_a")


def cap_vram(gb=9.5):
    """The GPU may be shared: fail inside this process instead of exceeding ~gb GB."""
    torch.cuda.set_per_process_memory_fraction(gb * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory)


class Encoders:
    """SC-CLIP (fixed / original) and vanilla CLIP with per-image FLOPs measured once per input shape."""

    def __init__(self, kinds, vanilla):
        self.sc = {k: encoders.load_scclip(fixed=(k == "fixed"), device=DEVICE) for k in kinds}
        self.clip = encoders.load_clip(DEVICE) if vanilla else None
        self.flops = {}                  # (kind, shape) -> (patch, [CLS] block) per image; ("clip",) -> per image

    @torch.no_grad()
    def __call__(self, kind, x, need_cls=True):
        out_p, out_c = [], []
        for s in range(0, len(x), CHUNK):
            xs = x[s:s + CHUNK]
            key = (kind, tuple(xs.shape[1:]))
            if key not in self.flops:
                with FlopCounterMode(display=False) as fp:
                    p = self.sc[kind].encode_image(xs, return_all=True)
                with FlopCounterMode(display=False) as fc:
                    c = shared_cls.shared_cls(self.sc[kind])
                self.flops[key] = (fp.get_total_flops() / len(xs), fc.get_total_flops() / len(xs))
            else:
                p = self.sc[kind].encode_image(xs, return_all=True)
                c = shared_cls.shared_cls(self.sc[kind]) if need_cls else None
            out_p.append(p)
            out_c.append(c)
        return torch.cat(out_p), (torch.cat(out_c) if need_cls else None)

    @torch.no_grad()
    def vanilla_cls(self, x):
        if ("clip",) not in self.flops:
            with FlopCounterMode(display=False) as f:
                c = self.clip.encode_image(x)
            self.flops[("clip",)] = f.get_total_flops() / len(x)
            return c
        return self.clip.encode_image(x)


def head_key(spec, h):
    return (spec["encoder"], h[0], h[1], spec["final"])


@torch.no_grad()
def learn(enc, ds, specs, text):
    """One pass over the unlabeled train split per encoder kind -> {head key: dict(W, b)}, scene weights."""
    T = UPSTREAM_LEARN_TEMP[ds]
    heads, w_raw = {}, None
    for kind in sorted({s["encoder"] for s in specs}):
        sk = [s for s in specs if s["encoder"] == kind]
        alphas = sorted({h[0] for s in sk for h in s["heads"]})
        need_bg = any(s.get("weights") == "scene" for s in sk)
        accs = {a: pvcl.Stage1(text, a, need_bg=need_bg and a == 0.0) for a in alphas}
        dl = DataLoader(ImageList(f"{ds}_train", views.CENTRE), batch_size=128, num_workers=8, pin_memory=True)
        i = 0
        for x, _ in dl:
            p, _ = enc(kind, x.to(DEVICE, non_blocking=True), need_cls=False)
            idx = torch.arange(i, i + len(x))
            for a in accs.values():
                a.update(p, idx)
            i += len(x)
        pools = {a: acc.pool() for a, acc in accs.items()}
        for s in sk:
            for h in s["heads"]:
                k = head_key(s, h)
                if k not in heads:
                    heads[k] = pvcl.fit_head(pools[h[0]], text, T, cap=h[1], final=s["final"])
        if need_bg:
            w_raw = dh_pvcl.scene_weights(pools[0.0], accs[0.0].background(), text.shape[0])
        n_train = i
    return heads, w_raw, n_train


def views_of(spec):
    v = set(spec["globals"])
    if spec.get("flip"):
        v |= {"centre", "flip"}
    if spec.get("tiles"):
        v.add(spec["tiles"][0])
    return v


@torch.no_grad()
def evaluate(enc, ds, specs, heads, w_raw, text_cls):
    Tc, Tp = UPSTREAM_TEST_TEMPS[ds]["cls"], UPSTREAM_TEST_TEMPS[ds]["patch"]
    need = {(s["encoder"], v) for s in specs for v in views_of(s)}
    names = sorted({v for _, v in need})
    dl = DataLoader(ImageList(f"{ds}_test", views.MultiView(names)), batch_size=128, num_workers=8,
                    pin_memory=True, collate_fn=views.collate)
    vanilla = any(s["cls"] == "vanilla" for s in specs)
    preds = collections.defaultdict(list)
    seen = collections.Counter()               # (kind, view) -> images, for the FLOPs bookkeeping
    shapes = collections.defaultdict(lambda: torch.zeros(2, dtype=torch.float64))   # (kind, view) -> FLOPs
    n_clip = 0
    for batch in dl:
        B = len(batch[names[0]])
        tok, cls, maps = {}, {}, {}
        for kind, v in sorted(need):           # encode every needed (encoder, view)
            if v == "flip":
                x = torch.flip(batch["centre"].to(DEVICE, non_blocking=True), dims=[3])
            elif v == "native":
                groups = collections.defaultdict(list)
                for i, t in enumerate(batch["native"]):
                    groups[tuple(t.shape)].append(i)
                tok[(kind, v)] = []
                cl = torch.empty(B, text_cls.shape[0], device=DEVICE)
                for shp, ii in groups.items():
                    p, c = enc(kind, torch.stack([batch["native"][i] for i in ii]).to(DEVICE))
                    tok[(kind, v)].append((ii, p))
                    cl[ii] = fusion.cls_probs(c, text_cls, Tc)
                    shapes[(kind, v)] += torch.tensor(enc.flops[(kind, shp)]) * len(ii)
                cls[(kind, v)] = cl
                continue
            else:
                x = batch[v].to(DEVICE, non_blocking=True)
            x = x.flatten(0, 1) if x.dim() == 5 else x
            p, c = enc(kind, x)
            tok[(kind, v)], cls[(kind, v)] = p, fusion.cls_probs(c, text_cls, Tc)
            shapes[(kind, v)] += torch.tensor(enc.flops[(kind, tuple(x.shape[1:]))]) * len(x)
        van = fusion.cls_probs(enc.vanilla_cls(batch["centre"].to(DEVICE)), text_cls, Tc) if vanilla else None
        n_clip += B if vanilla else 0

        def hmaps(kind, v, hk, alpha, tokens=None):
            key = (kind, v, hk)
            if tokens is not None:
                return dh_pvcl.patch_probs(tokens, heads[hk], alpha)
            if key not in maps:
                maps[key] = dh_pvcl.patch_probs(tok[(kind, v)], heads[hk], alpha)
            return maps[key]

        def evidence(s, v):
            """pooled DH evidence [B,C] (global view) or [B,V,C] (tile view) of row s on view v."""
            kind, alphas = s["encoder"], [h[0] for h in s["heads"]]
            hks = [head_key(s, h) for h in s["heads"]]
            wr = w_raw if s.get("weights") == "scene" else None
            if v == "native":
                out = torch.empty(B, text_cls.shape[0], device=DEVICE)
                for ii, p in tok[(kind, v)]:
                    out[ii] = dh_pvcl.combine([hmaps(kind, v, hk, a, p) for hk, a in zip(hks, alphas)], alphas, s.get("combine", "sum_max"), wr)
                return out
            ms = [hmaps(kind, v, hk, a) for hk, a in zip(hks, alphas)]
            if v == "centre" and s.get("flip"):
                ms = [(m + fusion.unflip(hmaps(kind, "flip", hk, a))) / 2 for m, hk, a in zip(ms, hks, alphas)]
            e = dh_pvcl.combine(ms, alphas, s.get("combine", "sum_max"), wr)
            return e.view(B, -1, e.shape[-1]) if v in views.N_TILES else e

        for s in specs:
            kind = s["encoder"]
            g = [evidence(s, v) for v in s["globals"]]
            t, tc = None, None
            if s.get("tiles"):
                tv, sel = s["tiles"]
                t = evidence(s, tv)[:, sel]
                if s.get("local_cls"):
                    tc = cls[(kind, tv)].view(B, -1, text_cls.shape[0])[:, sel]
            pooled = fusion.fuse_views(g, t, s.get("tile_fusion", "max"))
            if s["cls"] == "vanilla":
                c = van
            else:
                gv = list(s["globals"]) + (["flip"] if s.get("flip") else [])
                c = fusion.cls_branch([cls[(kind, v)] for v in gv], tc)
            preds[s["row"]].append(fusion.paa(c, pooled, Tp).cpu())
        seen.update({k: B for k in need})
    n = len(dl.dataset)
    gf = {}
    for s in specs:                            # per-image GFLOPs of exactly what each row uses
        kind = s["encoder"]
        f = 0.0
        for v in list(s["globals"]) + (["flip"] if s.get("flip") else []):
            pc = shapes[(kind, v)] / n
            f += float(pc[0]) + (float(pc[1]) if s["cls"] == "shared" else 0.0)
        if s.get("tiles"):
            tv, sel = s["tiles"]
            pc = shapes[(kind, tv)] / n / views.N_TILES[tv]
            f += (float(pc[0]) + (float(pc[1]) if s.get("local_cls") else 0.0)) * len(sel)
        if s["cls"] == "vanilla":
            f += enc.flops[("clip",)]
        gf[s["row"]] = f / 1e9
    return {r: torch.cat(p) for r, p in preds.items()}, gf


def _weighted_ap(scores, gts, w):
    R, out = w.shape[0], []
    for c in range(gts.shape[1]):
        o = torch.argsort(scores[:, c], descending=True)
        y, ww = gts[o, c], w[:, o]
        tp, al, pos = torch.cumsum(ww * y, 1), torch.cumsum(ww, 1), (ww * y).sum(1)
        out.append(torch.where(pos > 0, (ww * y * tp / al.clamp_min(1e-9)).sum(1) / pos.clamp_min(1e-9),
                               torch.full((R,), float("nan"))))
    return torch.stack(out, 1) * 100


def bootstrap_delta(pa, pb, gts, R=200, seed=0):
    """95% CI of mAP(pa) - mAP(pb) over R paired image resamples (ties broken by sort order)."""
    g = torch.Generator().manual_seed(seed)
    n = len(gts)
    w = torch.stack([torch.bincount(torch.randint(0, n, (n,), generator=g), minlength=n).float() for _ in range(R)])
    d = _weighted_ap(pa, gts, w).nanmean(1) - _weighted_ap(pb, gts, w).nanmean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def run(ds, rows):
    cap_vram()
    torch.manual_seed(42)
    t0 = time.time()
    specs = [ROWS[r] for r in rows]
    enc = Encoders(sorted({s["encoder"] for s in specs}), any(s["cls"] == "vanilla" for s in specs))
    text, text_cls = encoders.text_features(next(iter(enc.sc.values())), classes_of(ds), DEVICE)
    heads, w_raw, n_train = learn(enc, ds, specs, text)
    t_learn = time.time() - t0
    print(f"[modules_a|{ds}] {len(heads)} PVCL heads from {n_train} train images ({t_learn:.0f}s)", flush=True)
    preds, gf = evaluate(enc, ds, specs, heads, w_raw, text_cls)
    y = label_matrix(f"{ds}_test")
    os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    b0 = preds.get("0")
    for s in specs:
        r = s["row"]
        torch.save(preds[r], os.path.join(OUT, "preds", f"{ds}_{r}.pt"))
        m = round(mAP(preds[r], y)[0], 2)
        exp = s["expected"]["map"][ds]
        rec = dict(time=time.strftime("%Y-%m-%d %H:%M"), git=git, dataset=ds, row=r, name=s["name"], mAP=m,
                   expected=exp, test_gflops_per_img=round(gf[r], 1), x_B0=round(gf[r] / B0_GFLOPS, 2),
                   wall_s=dict(learn=round(t_learn), total=round(time.time() - t0)))
        if b0 is not None and r != "0":
            rec["ci95_vs_B0"] = [round(v, 2) for v in bootstrap_delta(preds[r], b0, y.float())]
        with open(os.path.join(OUT, "runs.jsonl"), "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[modules_a|{ds}] row {r:>2s} {s['name']:55s} mAP {m:6.2f} (table {exp:6.2f}, {m - exp:+.2f})  "
              f"{rec['test_gflops_per_img']:6.1f} GF ({rec['x_B0']}x)" +
              (f"  CI vs B0 {rec['ci95_vs_B0']}" if "ci95_vs_B0" in rec else ""), flush=True)


def main(default_rows=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["voc07", "voc12", "coco", "nus"])
    ap.add_argument("--rows", default=",".join(default_rows) if default_rows else "all")
    a = ap.parse_args()
    run(a.dataset, list(ROWS) if a.rows == "all" else a.rows.split(","))


if __name__ == "__main__":
    main()
