# Count Before You Collect: Better Patch Banks for Training-Free Multi-Label Recognition

**A training-free improvement of PIAA (ICML 2026), with the same encoder and about the same test cost.**

CVPDL 2026 final project (National Taiwan University, Group 15). We reproduce *[CLS] is Not Enough: Multi-Label Recognition via Patch-Level Inference and Adaptive Aggregation* ([paper](https://arxiv.org/abs/2605.25821), [code](https://github.com/akang-wang/PIAA)), fix two reproducibility problems, and improve it in three training-free parts (A, B, C) that use only PIAA's own ViT-B/16, at ≈1× PIAA's test cost. Similar images, a stronger encoder (SigLIP2) and test-time crops are reported separately, as other experiments.

- **Report:** [`report/main_final.pdf`](report/main_final.pdf), IEEE format (source `report/main_final.tex`; tables from `tools/report_final_tables.py`). [`report/main.pdf`](report/main.pdf) is an earlier version that presented the crops as the main result.
- **Results:** [`results/no_siglip_scoring.json`](results/no_siglip_scoring.json) (ours = `abc_noxi`, each part, similar images, SigLIP2), [`results/one_encoder.json`](results/one_encoder.json) (leave-one-out), [`results/final_report.json`](results/final_report.json) (the 60 test-time crops).

## Results

Test mAP (%). Every choice is made on **training labels only**, and each test set is evaluated once. Differences come with 95% paired-bootstrap confidence intervals.

| Method | VOC2007 | VOC2012 | COCO | NUS-WIDE | Cost |
|---|---|---|---|---|---|
| TagCLIP (448 px, as reported by LoCo) | 92.5 | – | 72.3 | 41.7 | – |
| LoCo | 93.0 | – | 76.6 | 45.3 | – |
| PIAA (paper) | 92.5 | 92.2 | 73.2 | 50.6 | 1× |
| PIAA, batch-fixed, temperatures on train (our baseline B0) | 92.73 | 92.35 | 73.54 | 50.65 | 1× |
| **Ours: A + B + C** | **93.68** | **93.32** | **76.47** | **53.57** | **≈1×** |
| Δ vs. B0 [95% CI] | +0.94 [0.76, 1.13] | +0.97 [0.82, 1.12] | +2.93 [2.83, 3.03] | +2.94 [2.52, 3.25] | |

Cost, end to end (JPEG to scores, 2000 COCO test images, one RTX 3090): PIAA 621 img/s, ours 617 img/s, i.e. 1.01× ([`results/bench_one_encoder.json`](results/bench_one_encoder.json)). Ours adds one matrix product for the [CLS] head, one subtraction and one multiplication; the class descriptions are embedded once.

**Adding the parts one at a time** (everything selected on training labels at every step):

| Δ test mAP vs. B0 [95% CI] | VOC2007 | VOC2012 | COCO | NUS-WIDE |
|---|---|---|---|---|
| A: patch bank, [CLS] head | +0.28 [0.12, 0.43] | +0.24 [0.12, 0.36] | +1.09 [1.03, 1.18] | +1.71 [1.34, 2.04] |
| A + B: context subtraction, evidence scaling | +0.70 [0.49, 0.90] | +0.80 [0.65, 0.96] | +1.92 [1.85, 2.02] | +2.06 [1.72, 2.40] |
| **A + B + C: descriptions, prompts** | **+0.94** | **+0.97** | **+2.93** | **+2.94** |

**Each component alone on B0, and left out of A + B + C** (everything else re-selected on train):

| Component | Alone: VOC07 / VOC12 / COCO / NUS | Left out: VOC07 / VOC12 / COCO / NUS |
|---|---|---|
| A+B: patch bank with context subtraction | +0.52 / +0.56 / +0.90 / +0.71 | −0.47 / −0.45 / −1.27 / −0.67 |
| A: self-trained [CLS] head | +0.04 / +0.12 / +0.54 / +1.05 | −0.10 / −0.12 / −0.16 / −0.78 |
| B: context subtraction only | – | −0.40 / −0.47 / −0.32 / +0.00 |
| B: evidence scaling | +0.14 / +0.20 / +0.53 / +0.21 | −0.13 / −0.14 / −0.43 / −0.53 |
| C: class descriptions and prompts | +0.24 / +0.25 / +0.80 / +1.23 | −0.25 / −0.17 / −1.01 / −0.88 |
| Whole part A | | −0.56 / −0.49 / −1.63 / −1.47 |
| Whole part B | | −0.52 / −0.56 / −0.80 / −0.53 |

Every part is needed on every dataset. All intervals exclude zero except the [CLS] head alone on VOC2007 (+0.04) and context subtraction left out on NUS-WIDE (+0.00, the same configuration is selected with or without it).

## What we changed

**Reproducing PIAA** (report Sec. III):
- The paper's numbers depend on four per-dataset temperatures that are set in the code but not reported. We choose all of them on training labels.
- SC-CLIP's outlier repair reuses the first image's outliers for the whole batch, so features depend on the batch composition. Our fix processes each image on its own (+0.24 mAP on VOC2007); a patch for the original repository is in [`reproduce/`](reproduce/).

**Our method:** PIAA in blue; our parts A (orange), B (green) and C (purple).

![Pipeline](docs/pipeline_abc.png)

All parts are training-free and use only ViT-B/16. Each component has an "off" setting, and whether it is used is decided on training labels.

| Part | What it does | Code |
|---|---|---|
| A. Count before you collect | Run PIAA once on the unlabeled images and count how often each class is the top guess (n_c). The bank of class c keeps about n_c patches, at most one per image; refit and rescale to PIAA's score spread. The same guesses train a closed-form [CLS] head. | `piaa_ext/bank.py`, `piaa_ext/cls_branch.py` |
| B. Clean and weigh the evidence | Context subtraction (remove the image's mean patch from every patch); evidence scaling: score × (total patch evidence)^γ | `piaa_ext/bank.py`, `piaa_ext/evaluate.py` |
| C. Borrow extra context | CuPL-style class descriptions written by an LLM (Claude), and six scene prompt templates | `piaa_ext/text.py`, `piaa_ext/descriptions.py` |

The main method is run by `python -m piaa_ext.no_siglip_scoring` (configuration `abc_noxi`) and its leave-one-out by `python -m piaa_ext.one_encoder`.

## Other experiments

These need a second, larger encoder or much more compute, so they are not part of our method. Each row adds to the one above:

| Test mAP | VOC2007 | VOC2012 | COCO | NUS-WIDE | Cost |
|---|---|---|---|---|---|
| Ours: A + B + C | 93.68 | 93.32 | 76.47 | 53.57 | ≈1× |
| + similar images (k-NN propagation and prototypes, SigLIP2 image embeddings) | 94.22 | 93.99 | 77.82 | 55.20 | ≈1.4× |
| + SigLIP2 scoring (SigLIP2 replaces the B/16 [CLS] score) | 94.96 | 94.71 | 80.17 | 55.56 | ≈1.4× |
| + 60 test-time crops | 96.32 | 96.31 | 85.68 | 57.08 | ≈30× |
| PIAA + EVA02-L/14 (authors' rebuttal on OpenReview) | 93.6 | 93.7 | 80.1 | 49.8 | – |

Read the SigLIP2 row with care: PIAA with EVA02-L/14 already reaches 80.1 on COCO, so much of that gain may come from the encoder rather than from our method. A second run of the SigLIP2 row on another machine gave 79.80 on COCO (two temperature settings are nearly tied on train; report Sec. VI-B).

Cost, end to end on one RTX 4090 ([`results/bench_e2e.json`](results/bench_e2e.json)): PIAA 471 img/s; with SigLIP2 335 img/s (1.4×); with the 60 crops 15.8 img/s (30×). PIAA alone is bound by JPEG decoding and its speed varies between runs; an earlier run measured it at 712 img/s, which would make the ratios 2.1× and 45× ([`results/bench_e2e_run1.json`](results/bench_e2e_run1.json)). On an RTX 3090, where decoding takes a smaller share, similar images cost 3.6× PIAA ([`results/bench_one_encoder.json`](results/bench_one_encoder.json)).

**PIAA's blind spot.** PIAA resizes every image and keeps only its centre square, at one scale. On COCO, 9.3% of the positives lie entirely outside that square ([`results/no_siglip_scoring_analysis.json`](results/no_siglip_scoring_analysis.json), [`results/versions_analysis.json`](results/versions_analysis.json)):

| COCO test AP | All (mAP) | Small | Medium | Large | Outside the centre square |
|---|---|---|---|---|---|
| PIAA (B0) | 73.5 | 21.3 | 55.8 | 81.8 | 14.8 |
| **Ours: A + B + C** | 76.5 | 23.2 | 60.3 | 83.2 | 15.7 |
| + similar images | 77.8 | 24.8 | 62.5 | 84.2 | 20.3 |
| + SigLIP2 scoring | 80.2 | 27.6 | 67.0 | 89.0 | 26.6 |
| + 60 test-time crops | 85.7 | 36.3 | 75.8 | 89.6 | 34.7 |

Our method still looks at one 224 px centre view, so it cannot fix this. SigLIP2 sees the whole (squashed) frame, which helps objects outside the centre; the crops look closer and wider.

**Test-time crops.** 30 grid crops (1×1 to 4×4) of the centre square and 30 of the full frame, plus the [CLS] of every crop (`piaa_ext/crops.py`). It is not just more pixels: at equal compute, one high-resolution pass makes PIAA worse, while crops help (PIAA's classifier alone, temperatures on train, SC-CLIP throughput only; [`results/compute_matched_voc07.json`](results/compute_matched_voc07.json) and [`_coco`](results/compute_matched_coco.json), from an exploratory script not included in this package; the crop rows are from an earlier 14-crop version):

| PIAA, same classifier | VOC2007 mAP | img/s | COCO mAP | img/s |
|---|---|---|---|---|
| 224 px, one view (PIAA) | 92.75 | 1106 | 73.57 | 642 |
| 672 px, one pass | 91.51 | 54 | 71.12 | 53 |
| 14 crops of 224 px | 94.21 | 52 | 76.92 | 52 |

![Where PIAA fails and the version with crops succeeds](docs/gallery.png)
*The version with SigLIP2 scoring and 60 test-time crops ("Ours" row) against PIAA. Rows: image, CLIP's [CLS] attention, PIAA's patch scores (single centre view; hatched = never seen) and the version with crops, for the class named above each column. Below: top-k predictions (green = correct).*

Step-by-step ladder and pipeline of the version with crops:

![Ladder of the version with crops](docs/ladder.png)

![Pipeline with crops](docs/pipeline.png)

## Repository layout

```
piaa_ext/      the pipeline (python -m piaa_ext ...)
  extract.py     feature caches: SC-CLIP patches, B/16 [CLS], CLIP-L/14, EVA02-L/14, SigLIP2 embeddings
  crops.py       the 60-crop pass with every patch classifier
  evaluate.py    train-label selection; ladder / alone / leave-one-out of the version with crops; bootstrap CIs
  no_siglip_scoring.py  ours (A + B + C, ViT-B/16 only), each part, similar images and SigLIP2 scoring
  one_encoder.py        leave-one-out of A + B + C
  versions.py    earlier no-crop versions with SigLIP2 (each improvement alone), with the same search
  pvcl.py        PIAA's patch-bank classifier (port of its learn.py)
  bank.py, cls_branch.py, cross_image.py, text.py, descriptions.py, encoders/ (vendored CLIP, SC-CLIP)
tools/         analyses, cost benchmark, figures and LaTeX tables of the report
reproduce/     PIAA's original code (path fixes only), the SC-CLIP batch-fix patch and its test
scripts/       dataset download and check
report/        the final report (main_final.tex + PDF) and the earlier version (main.tex)
results/       no_siglip_scoring*.json, one_encoder.json, bench_one_encoder.json, versions*.json, bench_e2e*.json,
               final_report.json, final_analysis.json, compute_matched_*.json, gallery.json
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
python -m piaa_ext evaluate --dataset voc07   # full version (with crops): ladder / alone / leave-one-out -> results/final_report.json
python -m piaa_ext.no_siglip_scoring voc07 voc12 coco nus   # ours (A + B + C), each part, similar images, SigLIP2 -> results/no_siglip_scoring.json
python -m piaa_ext.one_encoder voc07 voc12 coco nus         # leave-one-out of A + B + C -> results/one_encoder.json
python -m piaa_ext versions --dataset voc07   # earlier no-crop versions with SigLIP2 -> results/versions.json
# or: python -m piaa_ext all --dataset voc07 voc12 coco nus
```
Crop pass time on an RTX 4090: about 10 minutes per VOC dataset, 2 hours on COCO and 3 hours on NUS-WIDE. The evaluation takes between 6 and 30 minutes per dataset, `versions` a few minutes.

`no_siglip_scoring` (ours) is crop-free: it extracts only PIAA's single 224 px centre view. `evaluate` and `versions` read every configuration from the crop cache; the no-crop versions there use only its view 0, the same centre view.

**Report figures and tables:**
```bash
python tools/analysis.py           # COCO object size, centre-crop blind spot, per-class gains -> results/final_analysis.json
python tools/versions_analysis.py  # the same COCO breakdown for B0, ours and ours + crops -> results/versions_analysis.json
python tools/bench_e2e.py          # end-to-end cost of PIAA, ours and ours + crops -> results/bench_e2e.json
python tools/no_siglip_analysis.py     # COCO object size and per-class gains of ours -> results/no_siglip_scoring_analysis.json
python tools/bench_one_encoder.py      # end-to-end cost of PIAA, ours and similar images -> results/bench_one_encoder.json
python tools/report_final_tables.py    # report/tables/final_*.tex (final report)
python tools/report_tables.py    # report/tables/*.tex (earlier version)
python tools/fig_ladder.py       # report/figs/ladder.pdf
python tools/fig_candidates.py   # candidate sheets used to choose the qualitative examples
python tools/fig_gallery.py      # report/figs/gallery.pdf (examples listed in results/gallery.json)
cd report && latexmk -pdf main_final.tex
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

林倩如 (b13901009), 狄豪飛 (R15922185), 洪理川 (R15944058), 廖榮健 (R15922184), 黃家福 (ntnu41347051S). CVPDL 2026, Group 15, National Taiwan University.

## Acknowledgements

- [PIAA](https://github.com/akang-wang/PIAA), [SC-CLIP](https://github.com/SuleBai/SC-CLIP) and [CLIP](https://github.com/openai/CLIP), whose code is included under the MIT License.
- [open_clip](https://github.com/mlfoundations/open_clip), [EVA-CLIP](https://github.com/baaivision/EVA) and SigLIP 2, for the pretrained encoders.

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Our code is released under the [MIT License](LICENSE).
