# Reproducing the original PIAA

- `learn.py`, `test.py` and `evaluate.py` are PIAA's official scripts ([akang-wang/PIAA](https://github.com/akang-wang/PIAA)). We changed only the data paths (`PIAA_DATA`) and the device settings.
- They import the encoder packages (`scclip`, `sclip`, `itaclip`) that ship with the official repository.

```bash
git clone https://github.com/akang-wang/PIAA          # next to this repository
cd reproduce
for d in voc07 voc12 coco nus; do                        # as in PIAA's piaa.sh
  PYTHONPATH=../../PIAA python learn.py --dataname $d --model scclip --k 512
  PYTHONPATH=../../PIAA python test.py  --dataname $d --model scclip
done
```

Our runs of the official code give 92.49 / 92.16 / 73.16 / 50.62 mAP on VOC2007 / VOC2012 / COCO / NUS-WIDE. The paper reports 92.5 / 92.2 / 73.2 / 50.6.

## The SC-CLIP batch bug

- **The bug.** SC-CLIP's outlier repair detects anomalous tokens in the *first* image of a batch and applies that repair to every image. Features therefore depend on which images share the batch: at batch size 128, 62.6% of patches have cosine below 0.99 to their single-image value.
- **The fix.** `scclip_batch_fix.patch` processes each image on its own. Apply it inside the official repository:
  ```bash
  cd ../../PIAA && patch -p1 < ../piaa-ext/reproduce/scclip_batch_fix.patch
  ```
  The vendored SC-CLIP in `piaa_ext/encoders/scclip/` already includes it (`visual.batch_fix = True`; set it to `False` for the original behaviour).
- **The test.** `python reproduce/test_batch_fix.py --split voc07_test` compares batched features with single-image features, with and without the fix.
