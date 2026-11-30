"""Check that every image listed in imageset/*_labels.txt exists (and decodes) under data/.

Usage: python scripts/check_dataset.py [voc07 voc12 coco nus] [--decode]
Writes missing/broken image ids to logs/missing_<split>.txt.
"""
import argparse
import os
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("PIAA_DATA", os.path.join(ROOT, "data"))

SPLITS = {
    "voc07": [("voc07train", "pascal/VOCdevkit/VOC2007/JPEGImages"),
              ("voc07val", "pascal/VOCdevkit/VOC2007/JPEGImages")],
    "voc12": [("voc12train", "pascal/VOCdevkit/VOC2012/JPEGImages"),
              ("voc12val", "pascal/VOCdevkit/VOC2012/JPEGImages")],
    "coco": [("cocotrain", "coco/train2014"), ("cocoval", "coco/val2014")],
    "nus": [("nuswidetrain", "nuswide/Flickr"), ("nuswideval", "nuswide/Flickr")],
}


def _check(args):
    path, decode = args
    if not os.path.isfile(path):
        return "missing"
    if decode:
        try:
            from PIL import Image
            with Image.open(path) as im:
                im.convert("RGB")
        except Exception:
            return "broken"
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=list(SPLITS))
    ap.add_argument("--decode", action="store_true", help="also fully decode each image")
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    all_ok = True
    for ds in a.datasets:
        for split, sub in SPLITS[ds]:
            lst = os.path.join(ROOT, "imageset", f"{split}_labels.txt")
            ids = [l.split(" ")[0].strip() for l in open(lst) if l.strip()]
            paths = [os.path.join(DATA, sub, i + ".jpg") for i in ids]
            with Pool(16) as p:
                res = p.map(_check, [(x, a.decode) for x in paths], chunksize=256)
            bad = [i for i, r in zip(ids, res) if r != "ok"]
            n_miss = sum(r == "missing" for r in res)
            n_broken = sum(r == "broken" for r in res)
            pct = 100.0 * (len(ids) - len(bad)) / max(1, len(ids))
            print(f"{split:14s} listed={len(ids):7d} ok={len(ids)-len(bad):7d} "
                  f"missing={n_miss:6d} broken={n_broken:5d} coverage={pct:6.2f}%")
            with open(os.path.join(ROOT, "logs", f"missing_{split}.txt"), "w") as f:
                f.write("\n".join(bad))
            all_ok &= not bad
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
