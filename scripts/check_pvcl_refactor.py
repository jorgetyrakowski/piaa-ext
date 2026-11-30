import torch
from piaa_ext.pvcl import learn_pvcl
from piaa_ext.run import load_feats, load_valid
from piaa_ext.extract import CACHE
c = torch.load(f"{CACHE}/clf/scclip/voc07_K512_T100.pt")
W, b = learn_pvcl(load_feats("scclip", "voc07_train"), torch.load(f"{CACHE}/text/voc07.pt"), K=512, temperature=100.0, valid=load_valid("voc07_train"))
print("max|dW|", float((W.cpu() - c["W"]).abs().max()), "max|db|", float((b.cpu() - c["b"]).abs().max()), "|W|", float(c["W"].abs().max()))
