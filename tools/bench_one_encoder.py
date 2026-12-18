"""Cost of the main method (A + B + C, one encoder) against PIAA, timed like tools/bench_e2e.py (JPEG to scores, 2000
COCO test images); "similar" adds the SigLIP2 pass and the k-NN step. 3 repeats, interleaved, median reported.
  python tools/bench_one_encoder.py   -> results/bench_one_encoder.json
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import open_clip  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from piaa_ext.config import PREPROCESS, RESULTS  # noqa: E402
from piaa_ext.data import ImageList  # noqa: E402
from piaa_ext.encoders import PRETRAINED, enable_shared_cls, load_scclip, patch_features, shared_cls  # noqa: E402

C, N_IMG, N_TRAIN, W = 80, 2000, 82081, 6


class Multi:
    def __init__(self, tfs):
        self.tfs = tfs

    def __call__(self, im):
        return [t(im) for t in self.tfs]


@torch.no_grad()
def main():
    sc = enable_shared_cls(load_scclip())
    n = "ViT-SO400M-14-SigLIP2"
    sig, _, pre = open_clip.create_model_and_transforms(n, pretrained=PRETRAINED[n], device="cuda")
    sig = sig.eval().half()
    r = lambda *s: torch.randn(*s, device="cuda").half()  # noqa: E731
    Wp, b, Wt, Wh, bh = r(512, C), r(C), r(512, C), r(1024, C), r(C)
    Etr, Str = F.normalize(torch.randn(N_TRAIN, 1152, device="cuda"), dim=-1).half(), r(N_TRAIN, C)

    def piaa(xs, ours=False):
        f = patch_features(sc, xs[0].to(sc.dtype)).half()
        z = F.normalize(shared_cls(sc).float(), dim=-1).half()
        q = z @ Wt
        if ours:
            m = f.mean(1, keepdim=True)
            q = 0.75 * q + 0.25 * (torch.cat([z, F.normalize(m[:, 0].float(), dim=-1).half()], 1) @ Wh + bh)  # [CLS] head
            f = F.normalize((f - 0.5 * m).float(), dim=-1).half()                                             # context subtraction
        p = F.softmax((f @ Wp + b).float() / 500, -1).amax(1)
        s = 0.9 * F.softmax(p, -1) + 0.1 * F.softmax(q.float(), -1)
        return s * p.sum(1, keepdim=True) ** 4 if ours else s                                                  # evidence scaling

    def similar(xs):
        s = piaa(xs, True)
        e = F.normalize(sig.encode_image(xs[1].half()).float(), dim=-1).half()
        v, i = (e @ Etr.T).topk(20, dim=1)
        return 0.7 * s + 0.3 * (F.softmax(v.float(), 1).half().unsqueeze(-1) * Str[i]).sum(1)

    cf = {"PIAA": ([PREPROCESS], piaa), "main": ([PREPROCESS], lambda x: piaa(x, True)), "similar": ([PREPROCESS, pre], similar)}
    t = {k: [] for k in cf}
    for rep in range(4):  # the first repeat only warms the disk cache
        for k, (tf, fn) in cf.items():
            dl = DataLoader(Subset(ImageList("coco_test", Multi(tf)), range(N_IMG)), batch_size=64, num_workers=W, pin_memory=True)
            for j, (xs, _) in enumerate(dl):
                if j == 3:
                    torch.cuda.synchronize()
                    t0, m = time.time(), 0
                fn([x.cuda(non_blocking=True) for x in xs])
                m = 0 if j < 3 else m + len(xs[0])
            torch.cuda.synchronize()
            v = m / (time.time() - t0)
            if rep:
                t[k].append(v)
    # GPU only: the same batch, no loading
    xs = [x.cuda() for x in next(iter(DataLoader(Subset(ImageList("coco_test", Multi([PREPROCESS, pre])), range(64)), batch_size=64)))[0]]
    g = {}
    for k, (_, fn) in cf.items():
        for j in range(60):
            if j == 10:
                torch.cuda.synchronize()
                t0 = time.time()
            fn(xs)
        torch.cuda.synchronize()
        g[k] = 64 * 50 / (time.time() - t0)
    med = {k: sorted(v)[1] for k, v in t.items()}
    out = dict(img_s=med, all=t, x_piaa={k: med["PIAA"] / v for k, v in med.items()}, gpu_only_img_s=g,
               gpu_only_x_piaa={k: g["PIAA"] / v for k, v in g.items()}, gpu=torch.cuda.get_device_name(0), workers=W)
    json.dump(out, open(os.path.join(RESULTS, "bench_one_encoder.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
