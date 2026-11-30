"""Dataset definitions (class names, splits, image roots) — mirrors PIAA/learn.py & PIAA/test.py."""
import os

import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("PIAA_DATA", os.path.join(ROOT, "data"))
IMAGESET = os.path.join(ROOT, "imageset")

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

# split name -> (label list file, image root, class list)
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
DATASETS = ["voc07", "voc12", "coco", "nus"]


def classes_of(dataset):
    return SPLITS[f"{dataset}_train"][2]


def read_split(split):
    """Returns (image ids, list of label-index lists)."""
    lst, _, _ = SPLITS[split]
    ids, labels = [], []
    with open(os.path.join(IMAGESET, f"{lst}_labels.txt")) as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if not parts[0]:
                continue
            ids.append(parts[0])
            labels.append([int(x) for x in parts[1:] if x != ""])
    return ids, labels


def label_matrix(split):
    ids, labels = read_split(split)
    C = len(SPLITS[split][2])
    y = torch.zeros(len(ids), C, dtype=torch.int32)
    for i, ls in enumerate(labels):
        for l in ls:
            y[i, l] = 1
    return y


class ImageList(Dataset):
    """Images of a split in list order. Missing/broken files return a black image and valid=False."""

    def __init__(self, split, transform):
        self.ids, _ = read_split(split)
        self.root = os.path.join(DATA_ROOT, SPLITS[split][1])
        self.transform = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        path = os.path.join(self.root, self.ids[i] + ".jpg")
        try:
            img = Image.open(path).convert("RGB")
            ok = True
        except Exception:
            img = Image.new("RGB", (224, 224))
            ok = False
        return self.transform(img), ok
