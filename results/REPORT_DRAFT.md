# Report draft: reproduction, analysis and extension of PIAA (ICML 2026)

> CVPDL final project. Base paper: *[CLS] is Not Enough: Multi-Label Recognition via Patch-Level Inference and Adaptive Aggregation* (ICML 2026, arXiv 2605.25821).
>
> - All numbers are test-set mAP.
> - **Every configuration is chosen on the train split**, never on test.
> - 95% CIs come from a paired bootstrap over test images.
> - Full details: `results/JOURNAL.md`, `results/TABLES.md`, `results/SUMMARY.md`.

## 1. Motivation
PIAA is training-free. It has two parts:
- **PVCL:** a GDA classifier learned on SC-CLIP patch features.
- **PAA:** a fusion of max-pooled patch scores with the [CLS] prediction.

We ask three questions:
1. Does it reproduce?
2. Where does its performance really come from, and what limits it?
3. How can it be improved without training?

## 2. Reproduction and reproducibility findings (Table 1)
- **Exact reproduction:** 92.49 / 92.16 / 73.16 / 50.62 (VOC07 / VOC12 / COCO / NUS); the paper reports 92.5 / 92.2 / 73.2 / 50.6.
- **Hidden per-dataset temperatures in the code:** Tp, Tc and the Stage-II T are set per dataset and not reported. With a single configuration (the VOC one), NUS drops from 50.7 to 44.9.
- **Stage II is inactive on VOC and NUS.** Stage II is the "dynamic filtering" proposed in the rebuttal. At the authors' temperatures it keeps 100% of the bank on VOC and 98.8% on NUS. When it does filter, it costs about 2.6 mAP on VOC. The Stage-II T is therefore one more calibration knob.
- **Batch bug in SC-CLIP:** the LOF outliers and the normalisation are computed from image 0 or from the whole batch, so results depend on batch size. Fixing it gives VOC07 +0.24 [0.03, 0.44].
- **The aggregation is not the bottleneck.** Even a supervised per-class fusion trained on train labels gains only +0.5 to +1.4. No label-free variant beats max-pool + softmax. We tried:
  - per-class and per-image α;
  - z-scoring;
  - GMM calibration;
  - spectral weights;
  - selective softmax.
- **Bank purity** (requested by three reviewers; COCO with GT boxes): 92.1% of Stage-I patches fall inside a box of their class, and the class is present in the image for 98% of them. The failures are classes confused with their context (skis and snowboard with snow, kite with sky).

## 3. Proposed method (training-free)
1. **Multi-scale patch branch.**
   - A 1×1 + 2×2 + 3×3 + 4×4 grid gives 30 crops of 224 px.
   - Each crop goes through SC-CLIP B/16 and the same PVCL classifier.
   - Per-class aggregation: max within each crop, then the mean over scales (or the global max).
2. **Local [CLS] plus a backbone ensemble.**
   - The B/16 [CLS] score is (global + max over crops) / 2.
   - It is averaged with the global [CLS] of CLIP L/14, EVA02-CLIP L/14 and SigLIP2-SO400M. The weights are chosen on train.
3. **Prompt templates and the Stage-II T** are also chosen on train.

## 4. Main results (Table 2)
| | Paper | Rebuttal (PIAA + EVA02-L/14) | **Ours, single config (4 train splits)** | **Ours, per-dataset config** |
|---|---|---|---|---|
| VOC07 | 92.5 | 93.6 | 93.37 (+0.63*) | **94.78** (+2.04*) |
| VOC12 | 92.2 | 93.7 | 92.92 (+0.62*) | **94.70** (+2.40*) |
| COCO | 73.2 | 80.1 | 78.66 (+5.47*) | **80.99** (+7.80*) |
| NUS | 50.6 | 49.8 | **54.36** (+3.66*) | **54.36** (+3.66*) |
| *+ SigLIP2 [CLS] (per-dataset config)* | | | | **95.14 / 94.99 / 81.87 / 54.89** (+2.41 / +2.69 / +8.67 / +4.19*) |

\* Δ against upstream PIAA (batch-fixed, hidden temperatures); the 95% CI excludes 0.

- **Strong [CLS] alone:** SigLIP2-SO400M zero-shot gives 88.77 / 88.61 / 67.48 / 44.23. The multi-scale patch branch adds +6 to +14 mAP on top of the best [CLS] alone.
- **Other training-free methods** (VOC07 / COCO / NUS): TagCLIP 92.5 / 72.3 / 41.7; LoCo (NeurIPS'26) 93.0 / 76.6 / 45.3.

## 5. Analysis
- **Patch × CLS ablation (Table 12).** The two improvements are **additive**:
  - multi-scale patches: +1.1 to +1.4 on VOC and +4 to +5 on COCO;
  - a strong [CLS]: +0.7 on VOC, +3.5 on COCO and +2.1 on NUS.
- **Is it just more compute? (Table 11)** At equal throughput (about 52 img/s), a single pass at 672 px is *worse* (VOC07 91.51, COCO 71.12), while 14 crops give 94.21 / 76.92. What matters is *how* the compute is spent.
- **Small objects (Table 4, Fig. 1).** On COCO the gain concentrates in small classes: +5.6 versus +1.6 for large ones, and the per-class gain correlates at −0.43 with object area. Examples: knife +10.6, mouse +8.3, cup +8.2.
- **Cost (Table 6).** 14 crops cost about 14× the FLOPs (52 img/s on an RTX 4090), and 30 crops run at about 25 img/s. Each extra [CLS] backbone adds one forward pass.

## 6. Negative results
- Adaptive aggregation, in every variant we tried.
- ProxyCLIP / DINOv2, both as the encoder and as feature propagation.
- Adaptive zoom: +0.1 to +0.3 over random crop selection, and it does not change the cost/accuracy curve.
- Building the PVCL bank from crops.
- Self-trained PVCL.
- Iterated purification.
- LoCo-style spatial alignment across scales.
- EVA02 dense patches with a ClearCLIP-style last block.
- SC-CLIP L/14 with the default (B/16) layer indices.

## 7. Limitations
- Higher inference cost: multi-scale crops plus extra [CLS] backbones.
- The single configuration loses about 1 to 1.5 mAP on VOC compared with the per-dataset one, because the best temperatures for NUS are not the best for VOC.
- Hyperparameters are selected with train labels, as with any method. The paper does not report how its own were chosen.

## 8. Figures
- `results/fig_maps_coco.png`: single-scale vs multi-scale maps with GT boxes. `results/fig_maps_coco_auto6.png` uses automatic example selection.
- `results/fig_pipeline.png`: pipeline diagram (gray = PIAA, orange = our extensions).
- `results/fig_temps.png`: PIAA's sensitivity to its hidden temperatures. Tc×Tp heatmaps per dataset; red marks the authors' choice, dashed marks the VOC choice.
