"""Paths and constants. Data and caches live outside the repository; set PIAA_DATA and PIAA_CACHE to move them."""
import os

from torchvision import transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("PIAA_DATA", os.path.join(ROOT, "data"))
CACHE = os.environ.get("PIAA_CACHE", os.path.join(ROOT, "cache"))
IMAGESET = os.path.join(ROOT, "imageset")
RESULTS = os.path.join(ROOT, "results")

DATASETS = ("voc07", "voc12", "coco", "nus")

# PIAA's per-dataset Stage-II temperature, set in its learn.py and not reported in the paper
UPSTREAM_LEARN_TEMP = {"voc07": 100.0, "voc12": 100.0, "coco": 0.01, "nus": 500.0}

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
# the single 224 px view of PIAA (resize the shorter side, centre crop)
PREPROCESS = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(CLIP_MEAN, CLIP_STD),
])
