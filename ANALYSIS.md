# PIAA — In-depth analysis (paper + reviews + code)

Paper: *[CLS] is Not Enough: Multi-Label Recognition via Patch-Level Inference and Adaptive Aggregation*, Wang et al., **ICML 2026** (arXiv 2605.25821). Repo: `PIAA/` (cloned from github.com/akang-wang/PIAA, commit `9349e00`).

The paper meets the course requirements: a top venue (ICML), published in 2026, in computer vision. The course also requires **our own innovation** on top of the paper; section 6 is the key part.

> Written before the experiments (2026-11-27). The results that followed are in `results/SUMMARY.md` and `results/JOURNAL.md`.

---

## 1. What the method does (technical summary)

**Problem:** **zero-shot / training-free** multi-label recognition with CLIP. The `[CLS]` token compresses the image into one vector, and small or secondary objects get lost.

**Pipeline** (ViT-B/16, 224×224 → 14×14 = 196 patches):

1. **"Disentangling" front-end** (not their contribution): SC-CLIP / SCLIP / ITACLIP. These are training-free open-vocabulary segmentation methods that modify CLIP's last-layer attention to get more local per-patch features.
2. **PVCL** (Patch-based Visual Classifier Learning), on **unlabeled** train images:
   - **Stage I:** each patch is assigned to the text-patch `argmax` class. Per class, the **K=512 lowest-entropy patches** are kept (softmax with temperature 60).
   - A **GDA** classifier is fitted: per-class means plus a shared covariance with trace-style shrinkage. This gives a closed-form linear classifier `w_c = Σ⁻¹μ_c`, `b_c = −½ μ_cᵀΣ⁻¹μ_c`.
   - **Stage II:** the bank is re-classified with this GDA and filtered per class with the threshold `q ≥ μ_q + σ_q` (about 16% of patches survive).
   - **Stage III:** the GDA is re-estimated with confidence-weighted means → final classifier.
   - This replaces the text classifier at the patch level, which reduces the *modality gap*.
3. **PAA** (Prediction Adaptive Aggregation), at test time:
   - per-patch probabilities (GDA softmax) → **per-class max-pool** over the 196 patches → **softmax across classes** → `S_patch`;
   - `S_cls` = softmax of vanilla CLIP `[CLS]` vs text;
   - `S_final = 0.9·S_patch + 0.1·S_cls`.

**Results (mAP):** SC-CLIP+PIAA = VOC12 92.2, VOC07 92.5, COCO 73.2, NUS 50.6.

**Ablation (Tab. 2):**
- SC-CLIP base: 88.8 / 89.1 / 68.8 / 43.3.
- PVCL alone: +2.4 to +2.6.
- PAA alone: +0.8 to +2.0.
- Both together: +3.4 to +7.3, a strong synergy on COCO/NUS.

## 2. What the reviews say (ICML 2026, final scores 4/5/4/4, Accept)

| Reviewer | Main criticisms | Really resolved? |
|---|---|---|
| J6JJ | Tab. 3 presents attention variants as "backbones"; the gain mixes SC-CLIP and PIAA; no SigLIP/EVA; K/α sensitivity differs between VOC and COCO/NUS; no patch-bank visualisation | Partly: they added EVA-02 and ViT-L, but **never SigLIP** |
| cBF7 | Limited novelty (training-free GDA already exists: Wang 2024b, Zhu 2024, Zhang 2025b); why so fast?; does `[CLS]` add noise? | Rhetorical answer; they admitted GDA is not novel |
| p6qp | **Error propagation** (a biased bank → GDA amplifies CLIP's bias); **in what sense is PAA "adaptive"?** (α is fixed); α=0.9 nearly ignores CLS; using unlabeled data is not entirely fair | **Not resolved**: "adaptive" = max-pool + fixed α |
| cwBx | Little qualitative analysis; sensitivity to K; **an adaptive mechanism for K?** | Dynamic filtering (Stage II) was added in the rebuttal; the reviewer says it only partly solves it |

**Gaps nobody closed** (= opportunities for us):
- The aggregation **is not adaptive**: a fixed global α and a fixed max-pool.
- **Error-propagation** risk in the bank, from co-occurrence bias ("rider" instead of "motorbike", "net" instead of "soccer", Fig. 6).
- **Small objects** fail because of patch resolution (Fig. 5: fork, remote). The paper admits this as a limitation.
- No SigLIP/SigLIP2 and no non-CLIP backbones.

## 3. What we found in the code (important)

### 3.1 Hidden hyperparameters, tuned per dataset (not in the paper)
The paper says there are only K=512 and α=0.9, "without per-dataset tuning". The code also has:

| Parameter | VOC07/12 | COCO | NUS | Where |
|---|---|---|---|---|
| GDA temperature in Stage II (`args.temperature`) | 100 | **0.01** | 500 | `learn.py:344-359` |
| CLS softmax temperature (`args.cls`) | 80 | 80 | **10** | `test.py:255-273` |
| Patch softmax temperature (`args.patch`) | 200 | 400 | 400 | `test.py:255-273` |
| GDA temperature at test | 500 (fixed) | 500 | 500 | `test.py:220` |
| Text temperature in Stage I | 60 | 60 | 60 | `learn.py:189` |

- The `*val_labels.txt` files **are the test splits** (VOC07 test = 4952, COCO val2014 = 40137), and there is no validation split. These temperatures were very likely chosen by looking at test.
- The temperatures control how much each branch actually weighs, so **α=0.9 is not the effective weight**: what matters is the combination of α and the temperatures.

**Evidence that the fusion is miscalibrated** (paper's Tab. 6):

| Class | CLS | Patch | PIAA | Effect of fusion |
|---|---|---|---|---|
| `mouse` (COCO) | 11.2 | **51.0** | 16.1 | destroys the best signal |
| `spoon` (COCO) | – | 31.6 | 23.0 | hurts |
| `bottle` (VOC) | – | 94.1 | 95.6 | helps |

The fixed fusion helps large classes and hurts several small ones.

### 3.2 Batch bug in SC-CLIP (`scclip/model.py:301-316`)
LOF detects "outlier" patches **per image**, but then:
```python
# 多张图片：... 使用第一张图的索引   ("with several images, use the indices of the first one")
outlier_indices = outlier_indices[0]
```
- With `batch_size=128`, the anomalous patches of **image 0** are "repaired" in **all 128 images**.
- Also, `mid_simi - torch.mean(mid_simi)` (in `custom_attn`) uses the mean over the whole batch.
- Result: features depend on which images share the batch, so they are **not deterministic with respect to order and batch size**. The fix is trivial and measurable.

### 3.3 It is not a "single forward pass"
`test.py` loads **two** models, vanilla CLIP (the `[CLS]` branch) and SC-CLIP (the patch branch), and runs **two** full ViT forwards. The paper claims a "single forward pass". SC-CLIP runs the first 10 layers unmodified, so the CLS branch could share almost all of it → about 2× faster at test time.

### 3.4 Other details / minor bugs
- `test.py:137` hardcodes `cuda:6`; `test.py:216` uses `torch.autocast("cuda:3")`. Data paths are hardcoded to `/data/public/...`.
- `--temperature` is `type=int`, but COCO uses 0.01 (overridden inside the code, not via the CLI).
- Stage I in the code uses a **text-probability-weighted mean**; the paper says an empirical mean (minor).
- In Stage II, patches can **change class** (they are re-assigned by the GDA `argmax`); the paper does not mention this.
- `param_estimation` uses `pinv` on a 512×512 matrix, which is fine. The covariance is **shared** across classes (LDA), with a single mode per class.
- A single prompt `"a photo of a {}"` (no prompt ensemble).
- `pycache` from Python 3.8 and 3.10 in the repo; the README asks for Python 3.10 + torch 2.7.1 cu118.

## 4. Limitations of the method (summary)

1. **Non-adaptive aggregation:** fixed global α + max-pool + softmax across classes. A softmax across classes is unusual for multi-label: an image with many objects "splits" its probability.
2. **Resolution:** 196 patches at 224 px, so small objects are lost (a stated limitation).
3. **Biased bank:** the seed is CLIP's text classifier, so co-occurrences (rider/motorbike, net/soccer) slip in and the GDA consolidates them.
4. **Unimodal classes:** one Gaussian per class with a shared covariance. "person" (face, legs, clothes…) is clearly multimodal. There is no background class.
5. **Ad-hoc calibration** with per-dataset temperatures.
6. No **label co-occurrence** modelling (a classic in multi-label).
7. Evaluated only on the CLIP family.

## 5. Resources and environment

- **GPU:** RTX 4090 (24 GB), driver 580.178.04, CUDA 13.0 (driver). **Working** since 2026-11-27. It was down because the module for kernel `7.0.0-44` was missing; fixed with `sudo apt install linux-modules-nvidia-580-open-$(uname -r) && sudo modprobe nvidia`, no reboot needed.
- Conda env `piaa` (Python 3.10, torch 2.7.1).
- **Disk:** ~789 GB free at the start. Data needed:
  - VOC07 (~0.9 GB), VOC12 (~2 GB);
  - COCO 2014 train+val (~19 GB);
  - NUS-WIDE (Flickr images, ~150k+60k). The download is the hard part; there are unofficial mirrors.
- **Estimated cost on the 4090:** extracting COCO train features (82k images) with ViT-B/16 at 224 takes minutes. NUS-WIDE and any multi-scale variant are the expensive parts.

## 6. Improvement ideas (candidates for the plan)

Ordered by impact / risk. All keep the **training-free** spirit.

**A. Reproduction + cleanup (mandatory, the base for everything)**
- Reproduce SC-CLIP+PIAA on VOC07/VOC12/COCO, and NUS if we get the data.
- Fix the LOF batch bug and measure the effect: does the mAP change? Does it depend on batch size?
- Cache patch and CLS features on disk once, so every aggregation ablation runs in seconds.

**B. Truly adaptive aggregation (suggested main contribution).** This answers p6qp's criticism and Tab. 6 directly.
- **Per-class α:** estimate a per-class "scale prior" from the unlabeled data, e.g. the mean fraction of patches activated per class, or CLS-vs-patch agreement on train. Small classes then trust the patches more, large classes the CLS.
- **Per-image α:** from the entropy or confidence of each branch.
- Replace max-pool with soft pooling (top-k mean, LogSumExp, generalized mean), and drop the softmax across classes (or calibrate with z-scores / ranks across images).
- Remove the per-dataset temperatures → a method without hidden hyperparameters, chosen on a held-out train split, never on test.

**C. Better bank / classifier (PVCL++)**
- Several prototypes per class (a Gaussian mixture or k-means within the class) for multimodal classes.
- An explicit **background** class to absorb context patches.
- A text prior on the mean (MAP estimate: μ_c = a mix of the visual mean and the text embedding) to limit drift / error propagation.
- A per-class adaptive K.

**D. Small objects: multi-scale / high-resolution inference**
- A sliding window at 336/448 px, or testing at a higher resolution (SC-CLIP already interpolates positional embeddings). It costs more, but it attacks the stated limitation.

**E. Label co-occurrence (training-free)**
- A co-occurrence matrix estimated from pseudo-labels on unlabeled train → score refinement. This attacks the co-occurrence bias of Fig. 6.

**F. Efficiency**
- Share the CLIP trunk between the CLS and patch branches → a true single forward pass.

**G. Backbones** (requested by J6JJ and not done): SigLIP2 / OpenCLIP. Risk: the segmentation front-ends are specific to the CLIP architecture.

**Cheap extras:** a prompt ensemble (80 ImageNet templates), an almost-free and standard improvement.

**Recommendation for the project:** **A + B as the core**, plus one or two of C/D/E as extensions depending on time; F as an engineering bonus.
