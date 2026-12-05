# Looking Wider and Learning from Better Patches

**A training-free recipe for open-vocabulary multi-label recognition, built on PIAA (ICML 2026).**

CVPDL 2026 final project (National Taiwan University). We reproduce *[CLS] is Not Enough: Multi-Label Recognition via Patch-Level Inference and Adaptive Aggregation* ([paper](https://arxiv.org/abs/2605.25821), [code](https://github.com/akang-wang/PIAA)), fix two reproducibility problems, and extend it without any training.

- **Report:** [`report/main.pdf`](report/main.pdf), 8 pages, IEEE format; LaTeX source in [`report/`](report/).
- **Results:** [`results/final_report.json`](results/final_report.json).

![Where PIAA fails and our pipeline succeeds](docs/gallery.png)
*Where PIAA fails and our pipeline succeeds. Rows: image, CLIP's [CLS] attention, PIAA's patch scores (single centre view; hatched = never seen) and ours, for the class named above each column. Below: top-k predictions (green = correct).*

## Results

Test mAP (%). Every choice is made on **training labels only**, and each test set is evaluated once. Differences come with 95% paired-bootstrap confidence intervals.

| Method | VOC2007 | VOC2012 | COCO | NUS-WIDE |
|---|---|---|---|---|
| TagCLIP (448 px, as reported by LoCo) | 92.5 | – | 72.3 | 41.7 |
| LoCo | 93.0 | – | 76.6 | 45.3 |
| PIAA (paper) | 92.5 | 92.2 | 73.2 | 50.6 |
| PIAA + EVA02-L/14 (paper rebuttal) | 93.6 | 93.7 | 80.1 | 49.8 |
| PIAA, batch-fixed, temperatures on train (our baseline B0) | 92.73 | 92.35 | 73.54 | 50.65 |
| **Ours** | **96.32** | **96.31** | **85.68** | **57.08** |
| Δ vs. B0 [95% CI] | +3.59 [3.18, 4.00] | +3.96 [3.62, 4.32] | +12.14 [11.93, 12.32] | +6.43 [5.87, 6.82] |

How each step adds up (gain over the previous step):

![Gain of each step](docs/ladder.png)

On COCO:
- AP on **small objects** rises from 21.3 to 36.3.
- AP on the 9.3% of positives that lie **outside the centre square** PIAA looks at rises from 14.8 to 34.7.

See Sec. V of the report for the single-component and leave-one-out analyses.

## What we changed

**Reproducing PIAA** (report Sec. III):
- The paper's numbers depend on four per-dataset temperatures that are set in the code but not reported. We choose all of them on training labels.
- SC-CLIP's outlier repair reuses the first image's outliers for the whole batch, so features depend on the batch composition. Our fix processes each image on its own (+0.24 mAP on VOC2007); a patch for the original repository is in [`reproduce/`](reproduce/).

**The pipeline:**

![Pipeline](docs/pipeline.png)

All components are training-free. Each one has an "off" setting, and whether it is used is decided on training labels.

| Question | Component | Code |
|---|---|---|
| Where to look | 30 grid crops (1×1 to 4×4) of the centre square **and** of the full frame | `piaa_ext/crops.py` |
| Which patches | Diverse patch bank: one confident patch per unlabeled image and class; context subtraction | `piaa_ext/bank.py` |
| How to score the whole image | Local [CLS], ensemble with CLIP-L/14, EVA02-L/14 and SigLIP2, self-trained [CLS] head | `piaa_ext/cls_branch.py` |
| | Prompt sets and LLM-written class descriptions | `piaa_ext/text.py` |
| | k-NN score propagation and global prototypes over the unlabeled training pool | `piaa_ext/cross_image.py` |
| | Evidence scaling: score × (total patch evidence)^γ | `piaa_ext/evaluate.py` |

## Repository layout

```
piaa_ext/      the pipeline (python -m piaa_ext ...)
  extract.py     feature caches: SC-CLIP patches, B/16 [CLS], CLIP-L/14, EVA02-L/14, SigLIP2 embeddings
  crops.py       the 60-crop pass with every patch classifier
  evaluate.py    train-label selection, ladder / alone / leave-one-out, bootstrap CIs
  pvcl.py        PIAA's patch-bank classifier (port of its learn.py)
  bank.py, cls_branch.py, cross_image.py, text.py, descriptions.py, encoders/ (vendored CLIP, SC-CLIP)
tools/         analyses, figures and LaTeX tables of the report
reproduce/     PIAA's original code (path fixes only), the SC-CLIP batch-fix patch and its test
scripts/       dataset download and check
report/        the report (LaTeX source + PDF)
results/       final_report.json, final_analysis.json, gallery.json
imageset/      image lists and labels (from PIAA)
```

## Reproducing

**Environment.** One GPU with 24 GB; we used an RTX 4090.
```bash
conda env create -f environment.yml && conda activate piaa
```

**Data.** Images go under `data/` (or set `PIAA_DATA`), with the layout of PIAA's image lists:
```
data/pascal/VOCdevkit/VOC2007/JPEGImages   data/pascal/VOCdevkit/VOC2012/JPEGImages
data/coco/train2014  data/coco/val2014  data/coco/annotations
data/nuswide/Flickr/<concept>/<image>.jpg
```
- VOC and COCO: `bash scripts/download_voc_coco.sh voc` and `... coco`.
- NUS-WIDE has no official image download. We used the unofficial Hugging Face mirror `moneyzz432/nus_wide`, which contains the `Flickr/` folder.
- `python scripts/check_dataset.py voc07 voc12 coco nus` checks that every listed image is present.

**Run.** Caches go to `cache/` (or `PIAA_CACHE`). About 140 GB for all four datasets: 67 GB of single-scale patch features and 66 GB of crop scores.
```bash
python -m piaa_ext extract  --dataset voc07   # single-scale features and [CLS] embeddings of all encoders
python -m piaa_ext crops    --dataset voc07   # the 60-crop pass
python -m piaa_ext evaluate --dataset voc07   # -> results/final_report.json (+ test scores in cache/preds_final)
# or: python -m piaa_ext all --dataset voc07 voc12 coco nus
```
Crop pass time on an RTX 4090: about 10 minutes per VOC dataset, 2 hours on COCO and 3 hours on NUS-WIDE. The evaluation takes between 6 and 30 minutes per dataset.

**Report figures and tables:**
```bash
python tools/analysis.py         # COCO object size, centre-crop blind spot, per-class gains -> results/final_analysis.json
python tools/report_tables.py    # report/tables/*.tex
python tools/fig_ladder.py       # report/figs/ladder.pdf
python tools/fig_candidates.py   # candidate sheets used to choose the qualitative examples
python tools/fig_gallery.py      # report/figs/gallery.pdf (examples listed in results/gallery.json)
cd report && latexmk -pdf main.tex
```

**The original PIAA**, with and without the batch fix: see [`reproduce/README.md`](reproduce/README.md).

## Citation

This project builds on:
```bibtex
@inproceedings{wang2026piaa,
  title     = {[CLS] is Not Enough: Multi-Label Recognition via Patch-Level Inference and Adaptive Aggregation},
  author    = {Wang, Akang and Deng, Xili and Hu, Zhanxuan and Zhao, Yi and Tai, Yonghang and Li, Huafeng},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026}
}
```

## Authors

*Team members to be added.*

## Acknowledgements

- [PIAA](https://github.com/akang-wang/PIAA), [SC-CLIP](https://github.com/SuleBai/SC-CLIP) and [CLIP](https://github.com/openai/CLIP), whose code is included under the MIT License.
- [open_clip](https://github.com/mlfoundations/open_clip), [EVA-CLIP](https://github.com/baaivision/EVA) and SigLIP 2, for the pretrained encoders.

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Our code is released under the [MIT License](LICENSE).
