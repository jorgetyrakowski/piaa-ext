import torch
from explore.compute_matched import pre
from piaa_ext.datasets import ImageList
from piaa_ext.extract import load_backbone, patch_features
m = load_backbone("scclip", "cuda")
for res in (448, 672):
    ds = ImageList("voc07_test", pre(res)); x = torch.stack([ds[i][0] for i in range(2)]).cuda()
    f = patch_features(m, "scclip", x, "cuda"); print(res, tuple(f.shape), bool(torch.isnan(f).any()))
