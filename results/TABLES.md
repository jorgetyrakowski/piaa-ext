# Tables for the report (draft; numbers come from results/*.json)

## Table 1. Reproduction and reproducibility findings (SC-CLIP ViT-B/16, mAP)
| | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| Paper | 92.5 | 92.2 | 73.2 | 50.6 |
| Original code (reproduced) | 92.49 | 92.16 | 73.16 | 50.62 |
| + SC-CLIP batch-bug fix | 92.73 | 92.30 | 73.19 | 50.70 |
| Single config (VOC temperatures) | 92.73 | 92.30 | 73.57 | 44.88 |

- Batch fix: Δ VOC07 +0.24 [95% CI +0.03, +0.44].
- Bank retention after Stage-II purification at the authors' learn T: VOC 100%, COCO 15%, NUS 98.8%.

## Table 2. Main results (training-free)
| Method | Selection | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|---|
| TagCLIP (AAAI'24) | – | 92.5 | – | 72.3 | 41.7 |
| LoCo (NeurIPS'26) | fixed τ | 93.0 | – | 76.6 | 45.3 |
| PIAA (paper) | per-dataset temperatures (on test?) | 92.5 | 92.2 | 73.2 | 50.6 |
| **Ours** (14 crops + local CLS), single config | VOC07 train | **94.21** | **93.74** | **76.92** | 48.85 |
| **Ours** (14 crops + local CLS), per-dataset config | own train | **94.21** | **93.74** | **78.64** | **51.11** |
| **Ours-final** (30 crops + prompts + Stage-II T), single config | train of all 4 datasets | 93.34 | 92.88 | 77.32 | 51.79 |
| **Ours-final**, per-dataset config | own train | **94.43** | **93.89** | **79.11** | **52.37** |
| **Ours-final + L/14 CLS**, single config | train of all 4 datasets | 93.35 | 92.90 | 78.24 | 53.46 |
| **Ours-final + L/14 CLS**, per-dataset config | own train | **94.60** | **94.23** | **80.25** | **53.56** |
| **Ours-final + CLS ensemble (B/16, L/14, EVA02-L/14)**, single config | train of all 4 datasets | 93.37 | 92.92 | 78.66 | **54.36** |
| **Ours-final + CLS ensemble**, per-dataset config | own train | **94.78** | **94.70** | **80.99** | **54.36** |
| **Ours-final + SigLIP2 CLS (ensemble)**, per-dataset config | own train | **95.14** | **94.99** | **81.87** | **54.89** |
| (reference) SigLIP2-SO400M zero-shot, CLS only | – | 88.77 | 88.61 | 67.48 | 44.23 |
| (rebuttal) PIAA + EVA02-CLIP ViT-L/14 | ? | 93.6 | 93.7 | 80.1 | 49.8 |

95% CIs of Δ vs PIAA (paired bootstrap), in VOC07 / VOC12 / COCO / NUS order:

| Variant | Per-dataset config | Single config |
|---|---|---|
| + SigLIP2 CLS | +2.41 [2.08, 2.77], +2.69 [2.40, 3.00], +8.67 [8.44, 8.85], +4.19 [3.73, 4.56] | – |
| + CLS ensemble | +2.04 [1.73, 2.36], +2.40 [2.12, 2.67], +7.80 [7.61, 7.98], +3.66 [3.27, 4.07] | +0.63 [0.28, 1.00], +0.62 [0.31, 0.94], +5.47 [5.30, 5.66], +3.66 [3.27, 4.05] |
| + L/14 CLS | +1.86 [1.57, 2.17], +1.92 [1.67, 2.18], +7.06 [6.86, 7.22], +2.86 [2.44, 3.30] | +0.62 [0.26, 0.98], +0.60 [0.30, 0.92], +5.04 [4.88, 5.21], +2.76 [2.36, 3.20] |
| Ours-final | +1.69 [1.40, 1.98], +1.59 [1.33, 1.82], +5.92 [5.76, 6.09], +1.67 [1.33, 2.02] | +0.60 [0.25, 0.96], +0.58 [0.27, 0.90], +4.12 [3.93, 4.30], +1.09 [0.79, 1.49] |
| Ours, 14 crops | COCO +5.45 [5.29, 5.60], NUS +0.41 [0.10, 0.72] | +1.48 [1.23, 1.74], +1.44 [1.19, 1.67], +3.73 [3.58, 3.88], NUS −1.86 [−2.34, −1.43] |

## Table 3. Multi-scale ablation (test, local CLS, Tp=100, Tc=40)
| Patch-branch aggregation | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| single-scale | 93.13 | 92.58 | 74.17 | 48.87 |
| max over the 14 views | 94.13 | 93.74 | 77.86 | 48.85 |
| max over global + 2×2 (5 views) | 93.95 | 93.56 | 76.84 | 48.86 |
| **mean over scales of the per-crop max** | **94.21** | 93.74 | 76.92 | 48.85 |
| LoCo-style aligned (logit average) | 94.14 | – | 76.45 | – |

## Table 4. COCO by object size
AP by the size of the largest instance of the class in the image, using the COCO area thresholds.

| | mAP | small | medium | large |
|---|---|---|---|---|
| PIAA (upstream, batch-fixed) | 73.19 | 20.39 | 55.86 | 81.57 |
| Ours (frozen) | 76.92 | 23.57 | 61.54 | 83.54 |
| Ours (max14) | 77.86 | 25.40 | 63.24 | 83.50 |

## Table 5. Aggregation ceiling and negative results
- Supervised per-class fusion (train labels, 18 features): 93.40 / 74.62 / 51.24 (VOC07 / COCO / NUS), vs 92.73 / 73.19 / 50.70 for PIAA.
- No label-free method beats PIAA's fusion. Tried: GMM, spectral weights, z-score, per-class and per-image α, selective softmax.

## Table 6. Cost vs number of views
RTX 4090; full extraction, i.e. SC-CLIP plus vanilla CLIP for every crop.

| Views | Grids | VOC07 test (s) | img/s | VOC07 mAP (frozen config) | COCO mAP (frozen VOC07 config) |
|---|---|---|---|---|---|
| 1 | 1×1 | ~20 (I/O-bound) | ~250 | 93.13 | 74.17 |
| 14 | 1+2×2+3×3 | 96 | 52 | 94.21 | 76.92 |
| 30 | +4×4 | 198 | 25 | 94.36 | 77.64 |

- FLOPs scale with the number of views: 14× and 30× the single-scale cost. LoCo reports 14× for 14 crops.
- The mAP numbers use the local CLS with Tp=100, Tc=40.

## Figure 1. `results/fig_maps_coco.png`
GDA maps of the target class with a shared colour scale and the GT box in cyan.
- Compares single-scale against multi-scale (max over the crops covering each location).
- `results/fig_maps_coco_auto6.png` shows automatically selected examples.

## Table 7. Where does the gain come from? Factorial ablation
Mean marginal effect of each factor; temperatures re-chosen on train for every cell.

| Factor | VOC07 | VOC12 | COCO |
|---|---|---|---|
| Multi-scale in the patch branch | +0.94 | +0.95 | +4.44 |
| Local CLS (crops in the CLS branch) | +0.76 | +0.86 | +1.01 |
| Scene prompt templates | +0.27 | −0.02 | +0.14 |

## Table 8. Adaptive zoom (COCO test)
Crops are chosen without labels from the global view.

| Local crops | 0 | 4 (2×2) | 6 | 8 | 12 | 13 (14 views) | 29 (30 views) |
|---|---|---|---|---|---|---|---|
| Adaptive (2×2 + peak@3×3) | 73.54 | 77.21 | 77.58 | 77.96 | 78.56 | – | – |
| Random, same budget | – | – | 77.31 | 77.65 | 78.44 | – | – |
| Fixed grid | – | 77.21 | – | – | – | 78.64 | 79.11 |

## Table 9. PVCL bank purity (COCO train, GT boxes)
| | Patches | Class present in the image | Centre inside a box of the class |
|---|---|---|---|
| Stage I (entropy top-K) | 40960 | 98.0% | 92.1% |
| After Stage II (T=0.01) | 6185 | 99.3% | 93.5% |

Worst classes (Stage I, fraction inside a box): hair drier 0.37, toaster 0.43, snowboard 0.57, skis 0.58, kite 0.62, mouse 0.70.

## Table 10. Front A: dense-encoder architecture, single-scale (config chosen on train)
| Dense encoder | VOC07 | COCO | Notes |
|---|---|---|---|
| SC-CLIP B/16 (PIAA) | 92.75 | 73.58 | |
| SC-CLIP L/14, B/16 layer indices | 91.50 | – | |
| SC-CLIP L/14, indices ×2 | 92.82 | 75.15 | rebuttal's CLIP-L/14 + PIAA: 68.8 COCO |
| ProxyCLIP (DINOv2 affinity on CLIP B/16 values) | 92.61 | – | |
| SC-CLIP B/16 + DINOv2 propagation, λ=0.3 / 0.6 / 1 | 92.62 / 92.38 / 92.00 | – | |
| EVA02-B/16 dense (ClearCLIP last block), EVA CLS | 93.31 (patch-only 90.57) | – | SC-CLIP patch-only: 91.60 |
| SC-CLIP B/16 + L/14 ensemble | 93.45 | 76.25 | |

## Table 11. Equal compute: one high-resolution pass vs crops
B/16; temperatures chosen on train.

| Variant | img/s (SC-CLIP), VOC07 / COCO | VOC07 | COCO |
|---|---|---|---|
| 224, single pass (PIAA) | 1106 / 642 | 92.75 | 73.57 |
| 224 + flip TTA | 567 / 621 | 92.82 | 73.70 |
| 448, single pass | 189 / 192 | 92.64 | 72.92 |
| 672, single pass | 54 / 53 | 91.51 | 71.12 |
| 14 crops of 224 (ours, both branches) | 52 | **94.21** | **76.92** |

## Table 12. Patch branch × CLS branch ablation
Test mAP; config chosen on train. Each cell is single-scale / multi-scale.

| CLS branch | VOC07 | COCO | NUS |
|---|---|---|---|
| B/16 global (PIAA) | 92.77 / 94.20 | 73.51 / 78.50 | 51.24 / 52.37 |
| B/16 global + local max | 93.32 / 94.43 | 75.26 / 79.11 | 51.87 / 52.07 |
| B/16 local + L/14 | 93.44 / 94.60 | 76.22 / 80.25 | 52.90 / 53.56 |
| EVA02-L/14 only | 93.58 / 94.78 | 76.61 / 80.72 | 52.39 / 53.36 |
| 3-way (0.25 / 0.25 / 0.5) | 93.50 / **94.82** | 76.98 / **80.99** | 53.34 / **54.36** |

## Table 13. CLS backbones alone (test mAP, raw cosine)
| | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| B/16 local | 86.86 | 84.73 | 62.35 | **44.52** |
| CLIP L/14 | 79.21 | 78.92 | 55.44 | 38.54 |
| EVA02-L/14 | 83.23 | 83.40 | 61.32 | 42.51 |
| SigLIP2-SO400M | **88.77** | **88.61** | **67.48** | 44.23 |

## Table 14. Generality across dense front-ends (paper Table 3 setting; config chosen on train)
| Front-end | VOC07 single-scale | VOC07 multi-scale | COCO single-scale | COCO multi-scale | Paper PIAA (VOC07 / COCO) |
|---|---|---|---|---|---|
| SC-CLIP (30 views) | 92.77 | **94.43** | 73.51 | **79.11** | 92.5 / 73.2 |
| SCLIP (14 views) | 92.22 | **93.84** | 74.19 | **78.23** | 91.7 / 73.0 |
| ITACLIP (14 views) | 92.54 | **94.00** | 75.35 | **79.07** | 92.3 / 74.6 |
