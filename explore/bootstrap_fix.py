"""Paired bootstrap over test images: SC-CLIP with batch fix vs upstream (no fix), upstream PAA temps."""
import numpy as np, torch
from piaa_ext import aggregate as agg
from piaa_ext.datasets import label_matrix
from piaa_ext.metrics import ap_per_class
from piaa_ext.run import cls_logits

torch.manual_seed(0)
for ds in ("voc07", "voc12"):
    sp = f"{ds}_test"; t = agg.UPSTREAM_TEST_TEMPS[ds]
    y = label_matrix(sp).cuda()
    cl = cls_logits(ds, sp).cuda()
    sc = {}
    for tag in ("scclip_nofix", "scclip"):
        m = torch.from_numpy(np.load(f"cache/maps/{tag}/{sp}_K512_T100.npy", mmap_mode="r")[:]).cuda()
        sc[tag] = agg.paa_upstream(m, cl, t["cls"], t["patch"])[0]
        del m
    base = {k: float(ap_per_class(v, y).nanmean()) for k, v in sc.items()}
    N = y.shape[0]; d = []
    for _ in range(1000):
        i = torch.randint(0, N, (N,), device="cuda")
        d.append(float(ap_per_class(sc["scclip"][i], y[i]).nanmean() - ap_per_class(sc["scclip_nofix"][i], y[i]).nanmean()))
    d = np.array(d)
    ap_n, ap_f = ap_per_class(sc["scclip_nofix"], y), ap_per_class(sc["scclip"], y)
    better = int((ap_f > ap_n).sum())
    print(f"{ds}: nofix={base['scclip_nofix']:.2f} fix={base['scclip']:.2f} delta={base['scclip']-base['scclip_nofix']:+.2f} "
          f"95%CI=[{np.percentile(d,2.5):+.2f},{np.percentile(d,97.5):+.2f}] P(delta<=0)={np.mean(d<=0):.3f} "
          f"classes improved {better}/{y.shape[1]}")
