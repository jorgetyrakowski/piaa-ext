import sys, torch
from piaa_ext.datasets import ImageList
from piaa_ext.extract import PREPROCESS, load_backbone, patch_features
for name in sys.argv[1:]:
    m = load_backbone(name, "cuda")
    ds = ImageList("voc07_test", PREPROCESS); x = torch.stack([ds[i][0] for i in range(8)]).cuda()
    fb = patch_features(m, name, x, "cuda"); f1 = torch.cat([patch_features(m, name, x[i:i+1], "cuda") for i in range(8)])
    print(name, tuple(fb.shape), "batch vs single min cos", round(float((fb * f1).sum(-1).min()), 5))
    del m; torch.cuda.empty_cache()
