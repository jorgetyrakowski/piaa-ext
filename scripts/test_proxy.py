import torch
from torch.utils.data import DataLoader, Subset
from piaa_ext.datasets import ImageList
from piaa_ext.extract import PREPROCESS, load_backbone, patch_features
m = load_backbone("proxy", "cuda")
ds = Subset(ImageList("voc07_test", PREPROCESS), range(8))
x = torch.stack([ds[i][0] for i in range(8)]).cuda()
fb = patch_features(m, "proxy", x, "cuda")
f1 = torch.cat([patch_features(m, "proxy", x[i:i+1], "cuda") for i in range(8)])
print("shape", tuple(fb.shape), "batch-vs-single min cos", float((fb * f1).sum(-1).min()), "nan", bool(torch.isnan(fb).any()))
