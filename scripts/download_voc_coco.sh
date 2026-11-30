#!/usr/bin/env bash
# Download + extract VOC2007, VOC2012, COCO2014 into data/ with the layout PIAA expects.
# Usage: bash scripts/download_voc_coco.sh voc|coco
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DL="$ROOT/downloads"; DATA="$ROOT/data"
mkdir -p "$DL" "$DATA/pascal" "$DATA/coco"

fetch() {  # resumable download
  local url="$1" out="$DL/$(basename "$1")"
  echo "[$(date +%T)] downloading $url"
  curl -L --fail --retry 10 --retry-delay 5 -C - -o "$out" "$url"
}

case "${1:-}" in
  voc)
    # Official Oxford host (thor.robots.ox.ac.uk) runs at ~60 KB/s from here; pjreddie mirror is fast.
    VOC=http://pjreddie.com/media/files
    fetch $VOC/VOCtrainval_06-Nov-2007.tar
    fetch $VOC/VOCtest_06-Nov-2007.tar
    fetch $VOC/VOCtrainval_11-May-2012.tar
    for f in VOCtrainval_06-Nov-2007.tar VOCtest_06-Nov-2007.tar VOCtrainval_11-May-2012.tar; do
      echo "[$(date +%T)] extracting $f"; tar -xf "$DL/$f" -C "$DATA/pascal"
    done ;;
  coco)
    # images.cocodataset.org runs at ~60 KB/s from here; this HF mirror hosts the
    # official zips (byte-identical sizes: 252872794 / 6645013297 / 13510573713).
    COCO=https://huggingface.co/datasets/GAIA-URJC/COCO_2014/resolve/main
    fetch $COCO/annotations_trainval2014.zip
    fetch $COCO/val2014.zip
    fetch $COCO/train2014.zip
    for f in annotations_trainval2014.zip val2014.zip train2014.zip; do
      echo "[$(date +%T)] extracting $f"; unzip -q -o "$DL/$f" -d "$DATA/coco"
    done ;;
  *) echo "usage: $0 voc|coco"; exit 1 ;;
esac
echo "[$(date +%T)] DONE $1"
