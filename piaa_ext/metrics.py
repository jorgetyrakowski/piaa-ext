"""mAP as in PIAA's evaluate.py (torchmetrics MultilabelAveragePrecision, macro over classes)."""
import torch
from torchmetrics.classification import MultilabelAveragePrecision


def ap_per_class(scores, y):
    """[C] AP in %, NaN for classes without positives."""
    m = MultilabelAveragePrecision(num_labels=scores.shape[1], average=None)
    return m(torch.as_tensor(scores).float(), torch.as_tensor(y).int()) * 100


def mAP(scores, y):
    return float(ap_per_class(scores, y).nanmean())
