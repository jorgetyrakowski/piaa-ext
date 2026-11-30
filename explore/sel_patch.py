"""N3: LoCo-style selective softmax at the PATCH level on PVCL's GDA logits (single-scale, VOC07).
Compatibility graph hand-written (LLM-style prior): classes that can legitimately share a local region
(part-whole, rider/vehicle, objects on furniture). Each class competes only with incompatible classes.
Temps chosen on train; compares with the plain softmax (upstream)."""
import itertools, os, numpy as np, torch, torch.nn.functional as F
from piaa_ext.datasets import PASCAL_CLASSES as CL, label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
COMPAT = [("person", x) for x in ("bicycle", "motorbike", "horse", "chair", "sofa", "dining table", "boat", "bottle", "dog", "cat", "car", "tv monitor")] + \
    [("chair", "dining table"), ("chair", "sofa"), ("bottle", "dining table"), ("potted plant", "dining table"), ("potted plant", "chair"),
     ("dog", "sofa"), ("cat", "sofa"), ("dog", "chair"), ("cat", "chair"), ("tv monitor", "sofa"), ("tv monitor", "chair"),
     ("bird", "boat"), ("car", "bus"), ("car", "motorbike"), ("car", "bicycle"), ("sheep", "cow"), ("horse", "cow")]
C = len(CL); M = torch.ones(C, C); M.fill_diagonal_(0)
for a, b in COMPAT:
    i, j = CL.index(a), CL.index(b); M[i, j] = M[j, i] = 0
M = M.cuda()
sp = lambda x, T: F.softmax(x * T, -1)
text = torch.load(f"{CACHE}/text/voc07.pt").cuda().float()
R = {}
for s in ("train", "test"):
    maps = np.load(f"{CACHE}/maps/scclip/voc07_{s}_K512_T100.npy", mmap_mode="r")
    c = torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"voc07_{s}.npy"))).cuda().float() @ text.T
    y = label_matrix(f"voc07_{s}").cuda()
    for gt in (100.0, 500.0, 2000.0):
        P = {"softmax": [], "selective": []}
        for i in range(0, maps.shape[0], 512):
            lg = torch.from_numpy(np.ascontiguousarray(maps[i:i + 512])).cuda().float() / gt
            P["softmax"].append(F.softmax(lg, -1).amax(1))
            e = torch.exp(lg - lg.amax(-1, keepdim=True))
            P["selective"].append((e / (e + e @ M)).amax(1))
        for name, lst in P.items():
            p = torch.cat(lst)
            for Tp, Tc in itertools.product((25, 50, 100, 200, 400), (10, 20, 40, 80)):
                R[(s, name, gt, Tp, Tc)] = float(ap_per_class(0.9 * sp(p, Tp) + 0.1 * sp(c, Tc), y).nanmean())
for name in ("softmax", "selective"):
    k = max((k[2:] for k in R if k[0] == "train" and k[1] == name), key=lambda k: R[("train", name) + k])
    print(f"voc07 patch-level {name:9s}: train={R[('train', name) + k]:.2f} test={R[('test', name) + k]:.2f} (gdaT, Tp, Tc)={k}")
