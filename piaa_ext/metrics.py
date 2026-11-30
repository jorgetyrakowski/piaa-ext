"""mAP exactly as PIAA/evaluate.py (torchmetrics MultilabelAveragePrecision, macro over classes)."""
import torch
from torchmetrics.classification import MultilabelAveragePrecision


def ap_per_class(scores, y):
    scores = torch.as_tensor(scores).float()
    y = torch.as_tensor(y).int()
    m = MultilabelAveragePrecision(num_labels=scores.shape[1], average=None)
    ap = m(scores, y) * 100
    return ap  # NaN for classes without positives (torchmetrics warns)


def mAP(scores, y):
    ap = ap_per_class(scores, y)
    return float(ap.nanmean()), ap.tolist()
