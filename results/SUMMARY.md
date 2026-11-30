# Results summary

Backbone: SC-CLIP ViT-B/16, K=512, unless noted. Test-split mAP. Configurations are always selected with **train** labels, never test.

# Round 1 (2026-11-27)

## 1. Reproduction (upstream code untouched except paths/GPU)
| | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| Paper | 92.5 | 92.2 | 73.2 | 50.6 |
| Upstream, reproduced | **92.49** | **92.16** | **73.16** | **50.62** |
| Our cached pipeline, no fix (`scclip_nofix`) | 92.49 | 92.15 | – | – |
| Our cached pipeline, **with batch fix** | 92.73 | 92.30 | 73.19 | 50.70 |

**SC-CLIP batch bug** (`scripts/test_batch_fix.py`, 256 VOC07 images):
- Upstream, bs=128 vs bs=1: 62.6% of patches have cos < 0.99 (min 0.77).
- With the fix, in fp32: min cos 0.9999.

## 2. Dependence on the hidden temperatures
Single VOC configuration (Tc=80, Tp=200) applied to all four datasets:

| | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| Per-dataset temperatures (upstream) | 92.73 | 92.30 | 73.19 | **50.70** |
| Single config (VOC) | 92.73 | 92.30 | **73.57** | **44.88** (−5.8) |
| CLS branch alone (softmax) | 87.32 | 86.73 | 65.55 | 46.62 |
| Patch branch alone (PVCL) | 91.98 | 91.59 | 70.30 | 45.06 |

- On COCO, the authors' temperature is not even the best one for COCO.
- On NUS, about 6 points depend on Tc=10. With the single config, PIAA falls below the CLS branch alone.
- The fusion is very sensitive: on VOC07 it ranges from 90.9 to 92.75 over a reasonable (Tc, Tp) grid. The best values lie along a ridge at Tp/Tc ≈ 2.5–5 on VOC and ≈ 40 on NUS.

## 3. Adaptive aggregation (all label-free)
| Variant | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| A0 auto temperature T=κ/σ (κp=0.5, κc=2, chosen on VOC07 train) | 92.74 | 92.34 | **73.59** | 44.71 |
| A1 per-class z-score (train statistics), α=0.8 | 92.19 | – | – | 46.93 |
| A1 z-score, α=0.5 | 91.19 | – | 70.41 | 49.16 |
| A2 per-class α (scale prior / separability) | ≤92.66 | ≤92.25 | ≤71.5 | ≤48.4 |
| A3 per-image α (spatial spread) | ≤91.84 | – | ≤71.2 | ≤49.3 |
| A4 soft pooling (top-k, LSE, GeM, per-class top-k) | ≤92.13 | – | ≤71.0 | ≤47.8 |
| Per-image temperature from cardinality (even with the *true* cardinality) | 91.3 | – | – | ~41 |

**Conclusions:**
- No "adaptive" aggregation beats max-pool + softmax with well-chosen temperatures.
- What matters is the **per-image normalisation across classes** and its temperature. Tuning it per image breaks the ranking across images.
- Cross-branch co-validation (pseudo-labels from one branch choose the other's temperature) points the right way (low Tc on NUS, high on VOC) but is not precise.

# Round 2 (2026-11-27)

## 4. Is the batch-fix gain real? (paired bootstrap, 1000 resamples of test images)
| | No fix | Fix | Δ | 95% CI | P(Δ≤0) | Classes improved |
|---|---|---|---|---|---|---|
| VOC07 | 92.49 | 92.73 | +0.24 | [+0.03, +0.44] | 0.012 | 11/20 |
| VOC12 | 92.15 | 92.30 | +0.15 | [−0.02, +0.30] | 0.045 | 14/20 |
| COCO / NUS | 73.16 / 50.62 | 73.19 / 50.70 | +0.03 / +0.08 | – | – | – |

→ This is a **reproducibility finding** (results depend on batch size), not a method improvement.

## 5. Aggregation ceiling: how much can ANY fusion of the two branches gain?
Supervised per-class logistic regression on 18 features of both branches, trained with train labels (`explore/headroom.py`):

| | VOC07 | COCO | NUS |
|---|---|---|---|
| Upstream PIAA (per-dataset temperatures) | 92.73 | 73.19 | 50.70 |
| Supervised per-class fusion (upper bound) | 93.40 | 74.62 | 51.24 |

→ Even **with labels**, adaptive fusion gains only 0.5–1.4 mAP. The aggregation is **not the bottleneck**; the quality of each branch's evidence is.

## 6. More label-free aggregation attempts (all negative vs softmax with a single config)
- **Per-class GMM calibration** (2-component EM, 1D and 2D): 26–83 mAP. The Gaussian assumption does not hold.
- **Three-view spectral weights** (Parisi et al. 2014; views = GDA, CLS, patch-text cosine): conditional independence is violated because views 1 and 3 share features. Best case: VOC 92.4, COCO 71.5, NUS 50.1.
- **z-sum with per-image centering:** NUS 49.7, but VOC 91.7 and COCO 71.4.
- **Selective softmax** (each class competes only with incompatible classes, LoCo-style):

  | Compatibility graph | VOC | COCO | NUS |
  |---|---|---|---|
  | Co-occurrence from true labels | 92.7 | 72.0 | 48.4 (+3.5) |
  | Pseudo-labels | ≤92.7 | 70.9 | 46.4 |
  | CLIP text similarity | 91.5 | 71.7 | 45.6 |

  Competition between visually similar classes is exactly the competition that helps.
- **Softmax perplexity:** at the best temperatures there is no common target value across datasets. On NUS the patch branch is almost uniform even at Tp=3200; the regime is linear and only the relative weight of the branches matters.

## 7. Multi-scale (14 crops)
14 crops per image (1×1 + 2×2 + 3×3, each at 224), with the single-scale PVCL classifier. VOC07 test, default VOC temperatures (Tp=200, Tc=80):

| Variant | VOC07 test |
|---|---|
| Single-scale | 92.73 |
| Mean over scales of the per-crop max | 94.08 (+1.35) |
| + CLS (global + local max)/2 | 94.19 |

**Protocol:** one configuration chosen with **VOC07 train** labels and frozen for all four datasets (`explore/ms_select.py`):
- patches = mean over scales of the per-crop max;
- CLS = (global + local max)/2;
- Tp=100, Tc=40.

| | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| Paper (per-dataset temperatures) | 92.5 | 92.2 | 73.2 | 50.6 |
| PIAA, single config (VOC) | 92.73 | 92.30 | 73.57 | 44.88 |
| **Multi-scale, frozen config** | **94.21** | **93.74** | **76.92** | 48.85 |
| LoCo (NeurIPS 2026, arXiv 2611.10321; SC-CLIP, training-free) | 93.0 | – | 76.6 | 45.3 |

Ablation (test, frozen CLS and temperatures):

| Variant | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| Single-scale + local CLS | 93.13 | 92.58 | 74.17 | 48.87 |
| Max over the 14 views | 94.13 | 93.74 | **77.86** | 48.85 |
| Mean over scales of the per-crop max | **94.21** | 93.74 | 76.92 | 48.85 |

- **NUS:** at Tp=100 the patch branch is nearly uniform.
  - The gain comes from the local CLS (+4.0 over the single config).
  - Multi-scale does not improve the NUS patch branch (45.05 vs 45.06), consistent with NUS concepts being scene-level.
  - With NUS's own temperatures it reaches about 51.3; those still have to be chosen on NUS train.
- **Per-class adaptive α across scales** (label-free scale prior): +0.1 on VOC and +0.6 on COCO over the mean, still below max-14 on COCO.
- **Cost:**
  - FLOPs: 14 crops × 2 models = 14× the single-scale cost.
  - Wall clock: 53 img/s in our pipeline vs about 183 img/s single-scale, which was I/O-bound. So about 3.5× slower in practice.

## 8. Full multi-scale protocol (selection on train, bootstrap CIs vs upstream PIAA)
| | Paper | MS, single config (VOC07 train) | MS, per-dataset config (own train) |
|---|---|---|---|
| VOC07 | 92.5 | **94.21** (+1.48 [1.23, 1.74]) | **94.21** |
| VOC12 | 92.2 | **93.74** (+1.44 [1.19, 1.67]) | **93.74** |
| COCO | 73.2 | **76.92** (+3.73 [3.58, 3.88]) | **78.64** (+5.45 [5.29, 5.60]) |
| NUS | 50.6 | 48.85 (−1.86 [−2.34, −1.43]) | **51.11** (+0.41 [0.10, 0.72]) |

COCO per-object-size analysis: see `results/JOURNAL.md` (T3) and `results/coco_size.json`.

## 9. Final pipeline (30 crops + scene/single prompts + Stage-II T chosen on train; `piaa_ext/multiscale_final.py`)
| | Paper | Single config (4 train splits) | Per-dataset config (own train) |
|---|---|---|---|
| VOC07 | 92.5 | 93.34 (+0.60*) | **94.43** (+1.69*) |
| VOC12 | 92.2 | 92.88 (+0.58*) | **93.89** (+1.59*) |
| COCO | 73.2 | 77.32 (+4.12*) | **79.11** (+5.92*) |
| NUS | 50.6 | 51.79 (+1.09*) | **52.37** (+1.67*) |

\* Δ against upstream PIAA (batch fix, hidden per-dataset temperatures), significant by bootstrap (95% CI > 0).

Other findings from this round:
- Stage-II purification is inactive on VOC and NUS at the authors' temperatures. The learn T is one more calibration knob.
- LoCo-style aligned averaging does not beat the per-crop max.
- A PVCL bank built from the crops is neutral.
- Details in `results/JOURNAL.md`.

## 10. Final + CLIP L/14 CLS (bootstrap vs upstream PIAA)
| | Paper | Single config (4 train) | Per-dataset config |
|---|---|---|---|
| VOC07 | 92.5 | 93.35 (+0.62*) | **94.60** (+1.86*) |
| VOC12 | 92.2 | 92.90 (+0.60*) | **94.23** (+1.92*) |
| COCO | 73.2 | 78.24 (+5.04*) | **80.25** (+7.06*) |
| NUS | 50.6 | 53.46 (+2.76*) | **53.56** (+2.86*) |

Front A (architecture):
- L/14 with scaled SC-CLIP indices helps on COCO.
- ProxyCLIP / DINOv2 does not help.
- The CLS of a second backbone (L/14) is complementary.

## 11. Final + CLS ensemble (B/16, L/14, EVA02-L/14); bootstrap vs upstream PIAA
| | Paper | Rebuttal (PIAA + EVA02-L/14) | Single config | Per-dataset config |
|---|---|---|---|---|
| VOC07 | 92.5 | 93.6 | 93.37 (+0.63*) | **94.78** (+2.04*) |
| VOC12 | 92.2 | 93.7 | 92.92 (+0.62*) | **94.70** (+2.40*) |
| COCO | 73.2 | 80.1 | 78.66 (+5.47*) | **80.99** (+7.80*) |
| NUS | 50.6 | 49.8 | **54.36** (+3.66*) | **54.36** (+3.66*) |

## 12. Current best: + SigLIP2 CLS (per-dataset config chosen on train)
| | Paper | Rebuttal (EVA02-L) | SigLIP2 alone | **Ours** | Δ vs upstream PIAA [95% CI] |
|---|---|---|---|---|---|
| VOC07 | 92.5 | 93.6 | 88.77 | **95.14** | +2.41 [2.08, 2.77] |
| VOC12 | 92.2 | 93.7 | 88.61 | **94.99** | +2.69 [2.40, 3.00] |
| COCO | 73.2 | 80.1 | 67.48 | **81.87** | +8.67 [8.44, 8.85] |
| NUS | 50.6 | 49.8 | 44.23 | **54.89** | +4.19 [3.73, 4.56] |
