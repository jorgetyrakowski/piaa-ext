# PIAA-ext: reproduction, analysis and extension of PIAA

CVPDL final project (NTU). We reproduce **PIAA**, *[CLS] is Not Enough: Multi-Label Recognition via Patch-Level Inference and Adaptive Aggregation* (ICML 2026, [arXiv 2605.25821](https://arxiv.org/abs/2605.25821), [code](https://github.com/akang-wang/PIAA)). We then analyse it and improve it, training-free.

**Result.** Test mAP goes from **92.5 / 92.2 / 73.2 / 50.6** (paper) to **95.34 / 95.01 / 82.16 / 55.70** on VOC07 / VOC12 / COCO / NUS-WIDE. Every configuration is chosen on train labels only. Each improvement is also measured alone, with a 95% paired-bootstrap CI.

- `results/pdf/PIAA_individual_contributions.pdf`: one-page table, the individual gain of every idea that worked.
- `results/pdf/PIAA_team_report.pdf`: full report (reproduction, findings, method, results, analyses, negative results).
- `results/JOURNAL.md`: complete experiment log, newest first. It names the script and the result file of every experiment.

---

## 1. Background: what PIAA does

PIAA is a training-free multi-label classifier built on CLIP. It has two branches:

1. **Patch branch.**
   - Dense patch features come from SC-CLIP (ViT-B/16).
   - **PVCL** learns a visual patch classifier from the *unlabeled* train images:
     - Stage I keeps, for each class, the 512 patches with the lowest text entropy;
     - Stage II purifies this bank;
     - Stage III fits a GDA (shared-covariance Gaussian) classifier on it.
   - An image's patch score is the max over its patches.
2. **[CLS] branch.** Cosine similarity between the global image embedding and the text embeddings.

**PAA fusion:** `0.9 · softmax(Tp · patch) + 0.1 · softmax(Tc · cls)`.

## 2. Results

### 2.1 Main results (test mAP, %)

| | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| PIAA (paper) | 92.5 | 92.2 | 73.2 | 50.6 |
| PIAA, original code (our reproduction) | 92.49 | 92.16 | 73.16 | 50.62 |
| PIAA + SC-CLIP batch-bug fix | 92.73 | 92.30 | 73.19 | 50.70 |
| PIAA rebuttal best (+ EVA02-L/14) | 93.6 | 93.7 | 80.1 | 49.8 |
| Ours v1 (multi-scale patches + local [CLS] + [CLS] ensemble) | 95.14 | 94.99 | 81.87 | 54.89 |
| **Ours v2** (v1 + cross-image refinement + local SigLIP2 [CLS]) | **95.34** | **95.01** | **82.16** | **55.70** |
| Δ v2 vs. paper | +2.84 | +2.81 | +8.96 | +5.10 |

### 2.2 Individual contribution of each idea

Each idea is added **alone** to the same baseline B0 (PIAA + batch fix, temperatures chosen on train): 92.73 / 92.35 / 73.54 / 50.64. Each cell is Δ test mAP with its 95% paired-bootstrap CI; "ns" means not significant.

| Idea | Extra cost | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|---|
| Multi-scale patches (30 grid crops) | 30 image passes | +1.36 [1.13, 1.58] | +1.50 [1.26, 1.73] | **+4.95** [4.78, 5.11] | +1.30 [1.05, 1.51] |
| Local [CLS] (B/16 on the crops) | reuses the crops | +0.56 [0.39, 0.75] | +0.37 [0.23, 0.53] | +1.62 [1.53, 1.71] | +0.73 [0.47, 1.00] |
| [CLS] ensemble (CLIP L/14, EVA02-L, SigLIP2) | 3 extra models | **+1.56** [1.29, 1.84] | **+1.63** [1.40, 1.89] | +4.43 [4.24, 4.60] | **+2.94** [2.50, 3.28] |
| Prompt templates (single / scene, chosen on train) | none | +0.04 ns | +0.04 ns | −0.03 ns | +0.60 [0.34, 0.81] |
| **N1** LLM-written class descriptions | none | +0.22 [0.13, 0.31] | +0.25 [0.18, 0.32] | +0.92 [0.83, 1.00] | +0.83 [0.50, 1.10] |
| **T1** Context subtraction | none | +0.27 [0.13, 0.40] | +0.28 [0.17, 0.40] | +0.65 [0.57, 0.72] | +0.03 ns |
| **I1** k-NN score propagation | k-NN search | +0.17 [0.08, 0.26] | +0.14 [0.07, 0.21] | +0.36 [0.32, 0.40] | +1.75 [1.37, 1.96] |
| **I2** Global PVCL (visual class prototypes) | none | +0.16 [0.06, 0.27] | +0.12 [0.05, 0.19] | +0.25 [0.23, 0.28] | +1.04 [0.80, 1.28] |
| **I1 + I2** | k-NN search | +0.20 [0.09, 0.33] | +0.11 [0.01, 0.22] | +0.44 [0.39, 0.48] | +1.87 [1.49, 2.10] |

Notes:
- **Where the gain comes from.** The large gains (multi-scale, [CLS] ensemble) cost extra compute or models, and grid cropping already exists in LoCo / CDUL / TagCLIP. Our own label-free ideas (N1, T1, I1, I2) are smaller but almost free.
- **Not additive.** On top of the [CLS] ensemble, the cross-image ideas add only +0.0 to +0.8.
- **Different baselines.** N1 and T1 are measured against the authors'-temperature baseline (92.75 / 92.32 / 73.57 / 50.70).

### 2.3 Findings about the paper and its code

1. **The reproduction is exact:** 92.49 / 92.16 / 73.16 / 50.62.
2. **Hidden per-dataset temperatures.** Stage-II learn T is 100 / 0.01 / 500, Tc is 80 / 80 / 10, Tp is 200 / 400 / 400. With the single VOC setting, NUS drops from 50.7 to 44.9.
3. **Stage II ("dynamic purification") is inactive** on VOC (100% of patches kept) and on NUS (98.8% kept). The learn T acts as a calibration knob instead.
4. **SC-CLIP batch bug.** In batched inference, an image's features depend on the other images in its batch (Section 4.3). Fixing it gives VOC07 +0.24 [0.03, 0.44].
5. **Aggregation ceiling.** Even a *supervised* per-class fusion of the two branches gains only +0.5 to +1.4. Every label-free adaptive aggregation we tried fails.
6. **Small objects.** On COCO, the multi-scale gains concentrate on small classes: the correlation between per-class gain and object area is −0.43 (knife +10.6, mouse +8.3).
7. **Bank purity.** On COCO, 92.1% of Stage-I patches fall inside a ground-truth box of their class; the errors are context confusions (skis/snow, kite/sky). Image-level bank purity is 99.6% on VOC, 98% on COCO and only **65% on NUS**.
8. **PVCL is not limited by unlabeled data.** A 16× larger pool (VOC + COCO train) does not help VOC.

### 2.4 What did not work

All of these are documented in `results/JOURNAL.md` and in the team report:
- label-free adaptive aggregation (GMM, spectral, z-score, soft pooling, cardinality);
- co-occurrence / selective softmax;
- EM and self-training of PVCL;
- PVCL++ (background class, text prior, 2 prototypes): mixed;
- DINOv2 / ProxyCLIP features, EVA02 dense patches;
- adaptive zoom: marginal;
- rank-based Stage II: mixed;
- contrastive Stage-I selection: mixed;
- per-class prior correction: null;
- a larger unlabeled pool: negative;
- a single 672 px pass: worse than crops at equal compute.

## 3. Our ideas, briefly

- **Multi-scale patches.** PIAA runs on 1×1, 2×2, 3×3 and 4×4 grid crops (30 views) with the same PVCL classifier. Scores are max-pooled per crop, then averaged over scales or maxed over crops.
- **Local [CLS].** `(global [CLS] + max over crop [CLS]) / 2`.
- **[CLS] ensemble.** A weighted mean of the [CLS] cosines from B/16, CLIP L/14, EVA02-L/14 and SigLIP2-SO400M; the weights are chosen on train.
- **N1, LLM class descriptions** (CuPL-style). The text "a photo of a {}" is replaced or averaged with three visual sentences per class (`explore/class_descriptions.py`). The sentences were written by an LLM (Claude).
- **T1, context subtraction** (proposed by a teammate). Every patch becomes `normalize(x − β · mean_patches(x))`, both in the PVCL bank and at test time. It does not help NUS, where many labels *are* context (sky, grass, water).
- **I1, k-NN score propagation.** `s' = (1 − a) · s + a · Σ_j w_j s_j` over the k nearest images in the **unlabeled train pool**. The method is inductive: no test image is ever a neighbour, and train selection is leave-one-out.
- **I2, global PVCL.** PIAA's idea, applied to the global embedding: a class prototype is the mean embedding of the top-256 unlabeled train images for that class, fused as `(1 − λ) · s + λ · softmax(Tv · cos)`.

**Protocol.** Every knob (temperatures, β, k, a, λ, weights, templates) is chosen on **train labels**; test is never used for selection.

## 4. Getting started

### 4.1 Environment

Tested on Ubuntu with one RTX 4090 (24 GB) and 15 GB RAM, using Python 3.10, torch 2.7.1+cu118, Pillow 12.3 and numpy 2.2.6.

```bash
git clone https://github.com/akang-wang/PIAA.git PIAA          # upstream code (kept pristine, git-ignored)
conda create -n piaa python=3.10 -y && conda activate piaa
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r PIAA/requirements.txt scikit-learn pandas matplotlib pycocotools pillow timm open_clip_torch transformers sentencepiece
```
`environment.yml` has the full exported environment.

### 4.2 Data

Everything goes under `data/`; set `PIAA_DATA` to use another root. Splits and labels come from PIAA's lists in `imageset/`.

| Dataset | Source | Location |
|---|---|---|
| VOC 2007 / 2012 | `bash scripts/download_voc_coco.sh voc` | `data/pascal/` |
| COCO 2014 | `bash scripts/download_voc_coco.sh coco` | `data/coco/` (train2014, val2014, annotations) |
| NUS-WIDE | [`moneyzz432/nus_wide`](https://huggingface.co/datasets/moneyzz432/nus_wide) on Hugging Face, `Flickr.zip` (6.2 GB, 270,368 files) | unzip to `data/nuswide/Flickr/` |

Download NUS-WIDE with:
```bash
mkdir -p downloads data/nuswide
curl -L -o downloads/nus_Flickr.zip https://huggingface.co/datasets/moneyzz432/nus_wide/resolve/main/Flickr.zip
unzip -q downloads/nus_Flickr.zip -d data/nuswide/
python scripts/check_dataset.py          # checks every image listed in imageset/ exists (add --decode to open them)
```
NUS uses 150,000 train and 60,260 test images, and none are missing from this source.

### 4.3 The SC-CLIP batch bug and how to fix it

Upstream `scclip/model.py` mixes the images of a batch in three places:
1. **LOF outliers.** The outlier patches of **image 0** are used for the whole batch.
2. **`custom_attn` centring.** The similarity map is centred with the mean over the **whole batch**, not per image.
3. **`custom_attn` head order.** `mid_simi.repeat(num_heads, 1, 1)` expands the heads head-major, while q/k/v are batch-major. So image b gets the similarity maps of *other* images. The fix is `repeat_interleave(num_heads, dim=0)`.

`piaa_ext/backbones/scclip/model.py` contains the fixed version, behind the flag `visual.batch_fix`, which defaults to True. To fix the upstream code directly:
```bash
cd PIAA && patch -p1 < ../patches/scclip_batch_fix.patch
```
With batch size 1, the original and fixed code give identical features. `scripts/test_batch_fix.py` shows the batch dependence and checks that the fix removes it.

### 4.4 Reproduce upstream PIAA

```bash
cd repro_upstream     # upstream learn.py / test.py with path and device fixes only
PYTHONPATH=../PIAA python learn.py --dataname voc07 --model scclip --k 512
PYTHONPATH=../PIAA python test.py  --dataname voc07 --model scclip
```

### 4.5 Our cached pipeline

Features are extracted once to `cache/` (fp16 memmaps), and every experiment then runs on the caches. The full set takes about 210 GB; the SC-CLIP single-scale patches alone take 67 GB.

```bash
# 1. single-scale SC-CLIP patches + B/16 [CLS] + text embeddings (batch-fixed)
python -m piaa_ext.extract --splits voc07_train voc07_test --backbone scclip
# 2. PIAA (PVCL + PAA) on the cache -> results/runs.jsonl
python -m piaa_ext.run --dataset voc07 --backbone scclip
```

Repeat for `voc12`, `coco` and `nus`. Below, `$d` stands for a dataset name.

**Inputs of the final pipeline:**
```bash
PIAA_GRIDS=1,2,3,4 python -m piaa_ext.multiscale_final --dataset $d --splits train test   # 30-crop patches + local [CLS]
python -m piaa_ext.l14 extract --dataset $d --idx scaled --cls-only                        # CLIP L/14 [CLS]
python -m piaa_ext.eva_cls --dataset $d --model EVA02-L-14                                 # EVA02-L [CLS]
python -m piaa_ext.eva_cls --dataset $d --model ViT-SO400M-14-SigLIP2                      # SigLIP2 [CLS]
python -m piaa_ext.siglip_local --dataset $d                                               # local SigLIP2 [CLS]
```

**Final results:**
```bash
python -m explore.final_eval $d --grids 1234          # multi-scale + local [CLS]
python -m explore.final_cls_ens voc07 voc12 coco nus   # + [CLS] ensemble (B/16, L/14, EVA02-L)
python -m explore.cls_siglip voc07 voc12 coco nus      # + SigLIP2 in the ensemble (v1)
python -m explore.final_v2 voc07 voc12 coco nus        # + cross-image refinement and local SigLIP2 (v2)
```

**Individual contributions** (Section 2.2):
```bash
python -m explore.individual    voc07 voc12 coco nus   # multi-scale, local [CLS], templates, [CLS] ensemble, I1, I2
python -m explore.descriptions  voc07 voc12 coco nus   # N1 LLM class descriptions
python -m explore.context_sub   voc07 voc12 coco nus   # T1 context subtraction
python -m explore.new_ideas     voc07 voc12 coco nus   # N2 branch-level propagation, N3 per-class prior
python -m explore.piaa_crossimg voc07 voc12 coco nus   # I1 / I2 on upstream PIAA with the B/16 embedding
```

**Memory.** On a machine with little RAM, heavy jobs should go one at a time. Drop an executable script in `jobs/pending/` and run `scripts/queue.sh`; each job runs in its own systemd scope with `MemoryMax=9G`.

## 5. Repository layout

```
piaa_ext/                    our package
  backbones/                 clip, scclip (with batch fix), sclip, itaclip (copied from upstream); proxy.py, eva_dense.py
  datasets.py                class lists, splits (imageset/*.txt), image roots
  extract.py                 single-scale feature cache: cache/<backbone>/<split>.npy, cache/cls/<split>.npy, cache/text/
  pvcl.py                    PVCL Stage I-III (faithful port of upstream learn.py), streaming over the cache
  aggregate.py, metrics.py   PAA fusion and variants; mAP (torchmetrics, as upstream evaluate.py)
  run.py                     learn + evaluate on the cache
  multiscale.py, multiscale_final.py, pvcl_ms.py    grid crops (multi-scale pipeline)
  l14.py, eva_cls.py, siglip_local.py               CLIP L/14, EVA02 / SigLIP2 global and local embeddings
explore/                     one script per experiment (see results/JOURNAL.md for which produced what)
repro_upstream/              upstream learn.py / test.py with path and device fixes only
patches/                     scclip_batch_fix.patch for the upstream code
scripts/                     downloads, dataset check, sanity tests, memory-capped job queue
imageset/                    PIAA's split / label lists
results/                     JSON results, figures, TABLES.md, SUMMARY.md, JOURNAL.md, pdf/
report/                      LaTeX sources (team report, individual-contributions table)
notes/related_work.md        verified related work (LoCo, ZLaP, TagCLIP, ...)
ANALYSIS.md                  analysis of the paper, the reviews and the code
```

## 6. License and citation

Code under `piaa_ext/backbones/` and `repro_upstream/` is adapted from the PIAA repository (MIT, see `LICENSE.upstream`). If you use PIAA, cite the original paper:

```bibtex
@inproceedings{wang2026,
  title     = {[CLS] is Not Enough: Multi-Label Recognition via Patch-Level Inference and Adaptive Aggregation},
  author    = {Wang, Akang and Deng, Xili and Hu, Zhanxuan and Zhao, Yi and Tai, Yonghang and Li, Huafeng},
  booktitle = {Proceedings of the International Conference on Machine Learning},
  year      = {2026}
}
```
