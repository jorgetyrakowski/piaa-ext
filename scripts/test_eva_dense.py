import torch, torch.nn.functional as F
from piaa_ext.backbones.eva_dense import EvaDense
from piaa_ext.datasets import ImageList
from piaa_ext.extract import PREPROCESS
m = EvaDense("EVA02-B-16")
ds = ImageList("voc07_test", PREPROCESS); x = torch.stack([ds[i][0] for i in range(4)]).cuda()
ref = F.normalize(m.model.encode_image(x).float(), dim=-1)
chk = F.normalize(m.encode(x, check=True).float(), dim=-1)
print("check path vs encode_image cos:", (ref * chk).sum(-1).tolist())
f = m.encode(x); print("dense", tuple(f.shape), bool(torch.isnan(f).any()))
f1 = torch.cat([m.encode(x[i:i+1]) for i in range(4)]); print("batch indep min cos", float((f * f1).sum(-1).min()))
