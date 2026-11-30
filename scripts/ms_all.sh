#!/bin/bash
# multi-scale extraction chain: test splits first, then train splits (for config selection)
export TQDM_DISABLE=1
run() { conda run --no-capture-output -n piaa python -m piaa_ext.multiscale --dataset $1 --splits $2 2>&1 | grep -v -i "warn\|pkg_resources"; }
run voc07 train; run voc12 test; run coco test; run nus test; run voc12 train; run coco train; run nus train
echo done
