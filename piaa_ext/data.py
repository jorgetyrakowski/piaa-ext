"""Datasets: class names, splits (image lists of PIAA in imageset/), label matrices, images and cached arrays."""
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import CACHE, DATA_ROOT, IMAGESET

PASCAL_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "dining table", "dog", "horse", "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv monitor"]

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"]

NUS_CLASSES = [
    "airport", "animal", "beach", "bear", "birds", "boats", "book", "bridge", "buildings", "cars",
    "castle", "cat", "cityscape", "clouds", "computer", "coral", "cow", "dancing", "dog", "earthquake",
    "elk", "fire", "fish", "flags", "flowers", "food", "fox", "frost", "garden", "glacier",
    "grass", "harbor", "horses", "house", "lake", "leaf", "map", "military", "moon", "mountain",
    "nighttime", "ocean", "person", "plane", "plants", "police", "protest", "railroad", "rainbow", "reflection",
    "road", "rocks", "running", "sand", "sign", "sky", "snow", "soccer", "sports", "statue",
    "street", "sun", "sunset", "surf", "swimmers", "tattoo", "temple", "tiger", "tower", "town",
    "toy", "train", "tree", "valley", "vehicle", "water", "waterfall", "wedding", "whales", "window",
    "zebra"]

# split -> (label list in imageset/, image folder under DATA_ROOT, classes)
SPLITS = {
    "voc07_train": ("voc07train", "pascal/VOCdevkit/VOC2007/JPEGImages", PASCAL_CLASSES),
    "voc07_test": ("voc07val", "pascal/VOCdevkit/VOC2007/JPEGImages", PASCAL_CLASSES),
    "voc12_train": ("voc12train", "pascal/VOCdevkit/VOC2012/JPEGImages", PASCAL_CLASSES),
    "voc12_test": ("voc12val", "pascal/VOCdevkit/VOC2012/JPEGImages", PASCAL_CLASSES),
    "coco_train": ("cocotrain", "coco/train2014", COCO_CLASSES),
    "coco_test": ("cocoval", "coco/val2014", COCO_CLASSES),
    "nus_train": ("nuswidetrain", "nuswide/Flickr", NUS_CLASSES),
    "nus_test": ("nuswideval", "nuswide/Flickr", NUS_CLASSES),
}


def classes_of(dataset):
    return SPLITS[f"{dataset}_train"][2]


def read_split(split):
    """-> (image ids, list of label-index lists)."""
    lst = SPLITS[split][0]
    ids, labels = [], []
    with open(os.path.join(IMAGESET, f"{lst}_labels.txt")) as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if not parts[0]:
                continue
            ids.append(parts[0])
            labels.append([int(x) for x in parts[1:] if x != ""])
    return ids, labels


def image_path(split, i):
    ids, _ = read_split(split)
    return os.path.join(DATA_ROOT, SPLITS[split][1], ids[i] + ".jpg")


def label_matrix(split):
    ids, labels = read_split(split)
    y = torch.zeros(len(ids), len(SPLITS[split][2]), dtype=torch.int32)
    for i, ls in enumerate(labels):
        for c in ls:
            y[i, c] = 1
    return y


class ImageList(Dataset):
    """Images of a split in list order. A missing or broken file gives a black image and valid=False."""

    def __init__(self, split, transform):
        self.ids, _ = read_split(split)
        self.root = os.path.join(DATA_ROOT, SPLITS[split][1])
        self.transform = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        try:
            img, ok = Image.open(os.path.join(self.root, self.ids[i] + ".jpg")).convert("RGB"), True
        except Exception:
            img, ok = Image.new("RGB", (224, 224)), False
        return self.transform(img), ok


def load_feats(tag, split):
    """Cached [N, P, D] fp16 patch features (memmap)."""
    return np.load(os.path.join(CACHE, tag, f"{split}.npy"), mmap_mode="r")


def load_valid(split):
    p = os.path.join(CACHE, "valid", f"{split}.npy")
    return np.load(p) if os.path.exists(p) else None


def valid_mask(split):
    """Bool tensor of readable images, or None if all are readable."""
    v = load_valid(split)
    return None if v is None or v.all() else torch.from_numpy(v)
