"""Show that upstream SC-CLIP patch features depend on the batch, and that our fix removes it.

Reference = batch size 1 (upstream and fixed code are identical when B == 1).
Usage: python scripts/test_batch_fix.py [--split voc07_test] [--n 256] [--bs 128]
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from piaa_ext.datasets import ImageList  # noqa: E402
from piaa_ext.extract import PREPROCESS, load_backbone, patch_features  # noqa: E402


@torch.no_grad()
def feats(model, ds, bs, dev):
    out = []
    for x, _ in DataLoader(ds, batch_size=bs, num_workers=8):
        out.append(patch_features(model, "scclip", x.to(dev), dev).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="voc07_test")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args()
    dev = "cuda:0"
    ds = Subset(ImageList(a.split, PREPROCESS), range(a.n))
    m = load_backbone("scclip", dev, batch_fix=True)
    ref = feats(m, ds, 1, dev)
    report = {}
    for fix in (False, True):
        m.visual.batch_fix = fix
        f = feats(m, ds, a.bs, dev)
        cos = F.cosine_similarity(f, ref, dim=-1)  # [n, 196]
        report["fixed" if fix else "upstream"] = dict(
            max_abs_diff=float((f - ref).abs().max()), mean_cos=float(cos.mean()), min_cos=float(cos.min()),
            frac_patches_cos_below_0_99=float((cos < 0.99).float().mean()))
    print(json.dumps(report, indent=2))
    # fp16 batched kernels still flip a few discrete decisions (LOF quantile, simi<beta);
    # in fp32 the fixed model gives min cos 0.9999 vs bs=1 (see ANALYSIS.md). Upstream: ~60% of patches < 0.99.
    ok = report["fixed"]["frac_patches_cos_below_0_99"] < 1e-3
    print("PASS: fixed batch==bs1" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
