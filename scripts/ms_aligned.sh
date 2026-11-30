#!/bin/bash
# waits for the multi-scale chain, then extracts LoCo-style aligned maps (VOC07 test+train, COCO test)
export TQDM_DISABLE=1
# (no wait: launch directly)
run() { conda run --no-capture-output -n piaa python -m piaa_ext.multiscale --aligned --dataset $1 --splits $2 2>&1 | grep -v -i "warn\|pkg_resources"; }
run voc07 test; run voc07 train; run coco test
echo done
