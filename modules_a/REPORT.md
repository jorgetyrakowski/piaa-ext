# modules_a: training-free PIAA extensions (findings, results, module map)

`modules_a/` is a self-contained set of components plus **one module per result row**. It plugs into `piaa_ext` (datasets, backbones, metrics, temperatures) and needs no feature cache: every row runs end-to-end from raw images. This file is written for the mix-and-match phase. It covers what each component does, what it scored, what failed, and how it should combine with the components already in `piaa_ext/` and `explore/`.

- **Setup.** Training-free; SC-CLIP ViT-B/16; the paper's per-dataset temperatures (`piaa_ext.run.UPSTREAM_LEARN_TEMP`, `piaa_ext.aggregate.UPSTREAM_TEST_TEMPS`); the single prompt "a photo of a {}".
- **Baseline B0** (row 0) is upstream PIAA with the SC-CLIP batch fix: 92.75 / 92.31 / 73.17 / 50.69.
- **Compute is end-to-end.** It is the test-time GFLOPs per image of *every* encoder call the row needs (`torch.utils.flop_counter`; B0 = 69.9 = SC-CLIP 34.8 + vanilla CLIP 35.1). Feature caches never count as a saving. Learn-side cost is one SC-CLIP pass over the unlabeled train split for every row.
- **Selection.** Structural choices for rows 6-14 (cap = 2, tile count, fusion rule, view type, local [CLS] variant) were made on a leakage-free 10k-image COCO *train* hold-out, excluded from the banks. Each row was evaluated on test once. Rows 1-5 predate the hold-out protocol: their structure was chosen while looking at test results, so their CIs do not include selection effects.
- **Reproduction.** Every number below was re-measured by `python -m modules_a.runner` from raw images and matches the original experiments to 0.01 mAP.

```bash
PIAA_DATA=/path/to/data python -u -m modules_a.runner --dataset coco             # all rows
PIAA_DATA=/path/to/data python -u -m modules_a.rows.r14_native_6tiles_localcls --dataset voc07
```
- **Output:** `results/modules_a/runs.jsonl` (mAP, GFLOPs, paired-bootstrap CI vs row 0, the expected value) and `results/modules_a/preds/<dataset>_<row>.pt`.
- **Run times on one RTX 5070 Ti, all 16 rows (train + test):** VOC07 ≈ 3 min, VOC12 ≈ 3 min, COCO ≈ 21 min, NUS ≈ 33 min.

## 1. Main results (test mAP, %)

| Row | Module (`rows/`) | Method | VOC07 | VOC12 | COCO | NUS | avg | Compute |
|---|---|---|---|---|---|---|---|---|
| 0a | — | PIAA, paper (1 dp) | 92.5 | 92.2 | 73.2 | 50.6 | 77.13 | 69.9 (1.00×) |
| 0b | `r00b_original.py` | Original PIAA code (reproduction) | 92.49 (**−0.26**) | 92.16 (−0.15) | 73.16 (−0.01) | 50.61 (−0.08) | 77.10 (−0.13) | 69.9 (1.00×) |
| **0** | `r00_b0.py` | B0 = original + SC-CLIP batch fix | **92.75** | **92.31** | **73.17** | **50.69** | **77.23** | 69.9 (1.00×) |
| 1 | `r01_diversity_cap.py` | B0 + diversity-capped bank (<= 4 / image) | 92.68 (−0.07) | 92.30 (−0.01) | 74.02 (**+0.85**) | 51.06 (**+0.37**) | 77.52 (+0.28) | 69.9 (1.00×) |
| 2 | `r02_context_sub.py` | B0 + context subtraction alpha = 0.5 (teammate 1's T1) | 92.77 (+0.02) | 92.50 (**+0.19**) | 74.05 (**+0.88**) | 50.40 (**−0.29**) | 77.43 (+0.20) | 69.9 (1.00×) |
| 3 | `r03_flip_shared_cls.py` | B0 + flip view, shared-trunk [CLS] | 92.84 (**+0.09**) | 92.38 (+0.07) | 73.35 (**+0.18**) | 50.98 (**+0.29**) | 77.39 (+0.16) | 75.3 (1.08×) |
| 4 | `r04_dh_pvcl.py` | DH-PVCL: [raw, cap 2] + [context-subtracted], shared-trunk [CLS] | 93.21 (**+0.46**) | 92.70 (**+0.39**) | 74.57 (**+1.40**) | 51.08 (**+0.39**) | 77.89 (+0.66) | 37.7 (0.54×) |
| 5 | `r05_dh_flip.py` | DH-PVCL + flip | 93.35 (**+0.60**) | 92.77 (**+0.46**) | 74.77 (**+1.60**) | 51.38 (**+0.69**) | 78.07 (+0.84) | 75.3 (1.08×) |
| 6 | `r06_dh_2tiles.py` | DH-PVCL + 2 diagonal zoom tiles, max fusion | 93.30 (**+0.55**) | 93.03 (**+0.72**) | 76.19 (**+3.02**) | 51.24 (**+0.55**) | 78.44 (+1.21) | 107.2 (1.53×) |
| 7 | `r07_dh_flip_2tiles.py` | DH-PVCL + flip + 2 diagonal zoom tiles, max fusion | 93.34 (**+0.59**) | 93.07 (**+0.76**) | 76.30 (**+3.13**) | 51.50 (**+0.81**) | 78.55 (+1.32) | 144.9 (2.07×) |
| 8 | `r08_dh_4tiles_mean.py` | DH-PVCL + 4 zoom tiles, mean fusion | 93.87 (**+1.12**) | 93.47 (**+1.16**) | 77.04 (**+3.87**) | 51.73 (**+1.04**) | 79.03 (+1.80) | 176.7 (2.53×) |
| 9 | `r09_dh_4tiles_max.py` | DH-PVCL + 4 zoom tiles, max fusion | 93.91 (**+1.16**) | 93.62 (**+1.31**) | 77.77 (**+4.60**) | 51.39 (**+0.70**) | 79.17 (+1.94) | 176.7 (2.53×) |
| 10 | `r10_native.py` | DH-PVCL, native-aspect global view (tier S) | 93.38 (**+0.63**) | 93.22 (**+0.91**) | 75.26 (**+2.09**) | 50.89 (+0.20) | 78.19 (+0.96) | 54.2 (0.78×) |
| 11 | `r11_native_centre.py` | DH-PVCL, native-aspect + centre-crop views, max (tier 1) | 93.80 (**+1.05**) | 93.58 (**+1.27**) | 76.25 (**+3.08**) | 51.29 (**+0.60**) | 78.73 (+1.50) | 91.8 (1.31×) |
| 12 | `r12_centre_squash_2tiles.py` | DH-PVCL, centre + squash views, 2 diagonal squash tiles (tier M) | 93.99 (**+1.24**) | 93.76 (**+1.45**) | 77.33 (**+4.16**) | 51.60 (**+0.91**) | 79.17 (+1.94) | 144.9 (2.07×) |
| 13 | `r13_squash_4tiles_localcls.py` | DH-PVCL, squash view + 4 squash tiles + local [CLS] (tier L) | 94.37 (**+1.62**) | 94.30 (**+1.99**) | 78.60 (**+5.43**) | 51.92 (**+1.23**) | 79.80 (+2.57) | 188.3 (2.69×) |
| 14 | `r14_native_6tiles_localcls.py` | DH-PVCL, native view + 6 native tiles + local [CLS] (tier XL) | 94.82 (**+2.07**) | 94.63 (**+2.32**) | 79.94 (**+6.77**) | 52.11 (**+1.42**) | 80.38 (+3.14) | 280.2 (4.01×) |

Δ is vs row 0 (B0). **Bold** = the 95% paired-bootstrap CI vs B0 (200 resamples) excludes 0. Compute is test GFLOPs per image (× B0), averaged over the four datasets; it varies only for native-aspect views (±1 GFLOP). Values are the `modules_a` re-runs. They match the original experiments to 0.00 in 62 of 64 cells and to ±0.01 in two (NUS rows 5 and 13: float nondeterminism).

**Best per compute budget:**

| Budget | Row | Avg Δ vs B0 |
|---|---|---|
| < 1× | row 10 | +0.96 at 0.78× |
| ≈ 1× | row 5 | +0.84 at 1.08× |
| ≈ 1.3× | row 11 | +1.50 at 1.31× |
| ≈ 2× | row 12 | +1.94 |
| ≈ 2.7× | row 13 | +2.57 |
| ≈ 4× | row 14 | +3.14 |

## 2. Module map

### 2.1 Components (one idea per file)

| File | Idea | Used by rows |
|---|---|---|
| `batch_fix.py` | SC-CLIP batch-independence patch: per-image LOF outliers, per-image centring, `repeat_interleave`. Same fix as `piaa_ext`'s in-tree `visual.batch_fix`; this copy is the exact code behind the numbers | 0-14 |
| `shared_cls.py` | Vanilla-CLIP [CLS] from SC-CLIP's own trunk (block-11 hook + standard block 12). It replaces the second encoder | 3-14 |
| `encoders.py` | Loads SC-CLIP (fixed / original) and vanilla CLIP from `piaa_ext.backbones`; upstream-exact text features | all |
| `pvcl.py` | Upstream PVCL streamed over encoder batches: Stage I candidates (2048 per class, kept with their source-image index), Stage II, GDA (verbatim `param_estimation` or its closed form) | all |
| `diversity_cap.py` | Stage-I bank: at most `cap` patches per source image | 1, 4-14 |
| `context_sub.py` | `x − α · mean_patch(x)` on raw tokens, in the bank and at test time (teammate 1's T1) | 2, 4-14 |
| `dh_pvcl.py` | Two-head PVCL ([raw, cap 2] + [ctx α = 0.5]); head fusion `max_sum` / `sum_max`; scene-ness weights | 4-14 |
| `views.py` | `centre`, `flip`, `c_tiles` (2×2 of a 448 centre crop), `squash`, `sq_tiles` (2×2 of a 448² squash), `native` (short side 224, aspect kept), `nat_tiles` (2×3 at short side 448) | 3, 5-14 |
| `fusion.py` | `unflip`; view fusion (max / mean); [CLS] branch with local [CLS] (mean); PAA | all |
| `runner.py` | Shared train / test passes, FLOP accounting, mAP, CIs | all |

### 2.2 Rows (`rows/`; each file holds one `SPEC` that composes the components)

| Row | File | Composition |
|---|---|---|
| 0b | `r00b_original.py` | upstream encoder (batch-coupled) + upstream PVCL + vanilla CLIP [CLS] |
| 0 | `r00_b0.py` | 0b + `batch_fix` |
| 1 | `r01_diversity_cap.py` | 0 + `diversity_cap` (cap 4) |
| 2 | `r02_context_sub.py` | 0 + `context_sub` (α 0.5) |
| 3 | `r03_flip_shared_cls.py` | 0 + `shared_cls` + `views.flip` / `fusion.unflip` |
| 4 | `r04_dh_pvcl.py` | `dh_pvcl` (= `diversity_cap` cap 2 ⊕ `context_sub` α 0.5, scene weights) + `shared_cls` |
| 5 | `r05_dh_flip.py` | 4 + flip (= rows 3 + 4) |
| 6 | `r06_dh_2tiles.py` | `dh_pvcl` (equal) + `views.c_tiles` [TL, BR] + max fusion |
| 7 | `r07_dh_flip_2tiles.py` | 6 + flip |
| 8 | `r08_dh_4tiles_mean.py` | `dh_pvcl` + 4 `c_tiles` + mean fusion |
| 9 | `r09_dh_4tiles_max.py` | `dh_pvcl` + 4 `c_tiles` + max fusion |
| 10 | `r10_native.py` | `dh_pvcl` + `views.native` |
| 11 | `r11_native_centre.py` | 10 + `views.centre` (max over views) |
| 12 | `r12_centre_squash_2tiles.py` | `dh_pvcl` + `centre` + `squash` + 2 `sq_tiles` (max) |
| 13 | `r13_squash_4tiles_localcls.py` | `dh_pvcl` + `squash` + 4 `sq_tiles` (max) + local [CLS] |
| 14 | `r14_native_6tiles_localcls.py` | `dh_pvcl` + `native` + 6 `nat_tiles` (max) + local [CLS] |

**Implementation notes:**
- **Final GDA fit.** Rows 0-5 use the verbatim `param_estimation`; rows 6-14 use its closed form. Both are the same estimator, and they differ only by float rounding.
- **Head fusion.** Rows 4-5 fuse heads by per-head max, then a scene-weighted sum; rows 6-14 average the head maps, then take the max. The two agree within ±0.03.

## 3. Findings

1. **PIAA's second encoder is redundant.** SC-CLIP and vanilla CLIP ViT-B/16 share bit-identical weights up to block 11; SC-CLIP only modifies block 12 and adds post-hoc aggregation. So the [CLS] branch is `ln_post(block12(block-11 tokens)[0]) @ proj` on the SC-CLIP pass that the patch branch already runs:
   - cosine 1.00000 against `clip.load` on every test image;
   - 37.7 instead of 69.9 GFLOPs per image (−46%), at identical mAP;
   - the [CLS]-branch text embeddings come out bit-identical from SC-CLIP's text tower too.
   This saving is what pays for the extra views in rows 3-14.
2. **PVCL banks lack diversity.** The 512 lowest-entropy patches of a class come from a median of ~11 images: a few large, canonical instances, each covered by many neighbouring patches.
   - Capping patches per source image (`diversity_cap`) spreads the bank over ~28 images and smaller instances.
   - Gains land on small and medium objects (COCO class-size terciles +1.79 / +2.30 / +0.21).
   - The cap is the main bank-side driver. On its own, the raw head with a cap-2 bank gives VOC07 +0.13, COCO +1.21, NUS +0.37.
3. **Two hypotheses beat one merged bank.** The diverse raw head and the context-subtracted head make different errors. Late fusion (row 4) keeps both gains and removes context subtraction's NUS loss (row 2: −0.29 → row 4: +0.39). Merging both fixes into a single bank is much worse (COCO +0.39 instead of +1.40). The second head costs one 512×C matmul.
4. **Zoom tiles at native scale; max fusion for objects.**
   - 2× zoom tiles encoded at 224 (in-distribution for CLIP) reuse the same banks.
   - Per tile, take the max over patches; then the max over tiles; then the **max** with the global view ("present anywhere"). This gains +0.73 COCO over mean fusion (row 9 vs 8).
   - Mean fusion is better only on scene-label NUS (51.73 vs 51.39).
   - Two diagonal tiles give about 66% of the 4-tile COCO gain at 1.53×.
5. **The centre crop is a blind spot.** Every view of upstream PIAA, and of any pipeline built on `Resize + CenterCrop` (including 30 crops cut from a 672 centre crop), sees only the centre square of side = the short image side.
   - It hides **9.3% of COCO positives** (all boxes > 50% outside; 4.9% entirely outside) and 5.0-5.2% of VOC positives.
   - 20.6% of COCO test images have at least one hidden label.
   - The most-hidden classes are the known weak ones: VOC chair / bottle / potted plant / tv monitor; COCO fork / car / refrigerator / backpack / tv.
   - On the COCO hold-out, AP on hidden positives is 17.5, vs 75.8 on visible ones (centre view).
6. **Full-frame views fix it; native aspect beats squashing** (COCO hold-out, AP on hidden / visible positives):

   | View | AP hidden | AP visible | Note |
   |---|---|---|---|
   | centre | 17.5 | 75.8 | |
   | squash 224² | 28.7 | 74.2 | aspect distortion costs visible AP |
   | native (short side 224, ~14×20 patches, interpolated position embeddings) | 30.6 | 75.2 | |
   | centre 4 tiles | 19.4 | 79.3 | |
   | squash 4 tiles | 35.5 | 78.0 | |
   | native 6 tiles | 38.7 | 79.3 | |

   - Going from 4 to 6 native tiles adds nothing on visible positives. The gain is coverage, not view count.
   - At equal compute (≈ 2.7×), squash and native tie. Native wins only because it keeps scaling to 6 tiles.
   - Pairing a squashed view with the centre view (row 12) undoes the distortion.
7. **Local [CLS] must be averaged, not maxed.** The shared-trunk [CLS] of every tile, as `(global + mean over tiles) / 2`, gains +0.15 to +0.69 (largest on NUS). A **max** over tiles loses 0.4-1.4. Each tile's softmax at Tc = 80 must commit to some class, so background tiles add confident false positives, and the max also inflates the [CLS] weight.
8. **NUS (scene labels) gains least.**
   - Tiles and full-frame views are neutral there (row 10: +0.20, not significant). Only the local [CLS] and the flip help.
   - Abstract concepts (town, running, map) fail in both branches.
9. **Remaining errors.**
   - Look-alike siblings: 46 of COCO's top 50 false positives are pairs like knife ↔ scissors and spoon ↔ fork.
   - Border-truncated and small objects: hidden-positive AP is still ≈ 40 vs ≈ 80 for visible ones.

## 4. What did not work (not in `rows/`; Δ vs the same pipeline without it)

| Area | Tried | Result |
|---|---|---|
| Classifier head | per-class head weights (agreement, scene-ness) | ≤ ±0.03 (scene-ness kept in rows 4-5 only; equal weights everywhere else) |
| | more than 2 heads (raw / cap / ctx / ctx+cap) | ≤ the 2-head version |
| | pairwise LDA for confusable class pairs | −1.56 COCO (the pairs co-occur) |
| | covariance repair (Ledoit-Wolf, per-image residuals) | −0.1 |
| | wider Stage-I candidate pool (8192) | −0.6 |
| | multi-prototype classes; an extra class token | negative |
| Bank selection | context subtraction with α > 0.5 (0.75, 1.0) | worse than 0.5 |
| [CLS] branch | context removal from [CLS] (`cls − β · mean patch`) | negative |
| | more [CLS] weight (0.2, 0.3) | negative |
| | per-class choice of the [CLS] or fused branch | oracle ceiling ≤ +0.58: dropped |
| | local [CLS] by max over tiles | −0.4 to −1.4 |
| Patch calibration | background calibration, context negatives, augmentation consistency, scale pooling, centre-surround | negative or neutral |
| View fusion | per-class max / mean fusion via scene-ness | −0.1 to −0.3 (confounded: mean ≤ max lowers scene classes before the cross-class softmax; untested in a clean form) |
| | flip on top of zoom tiles | +0.0 to +0.3, within noise (row 7 vs 6) |

## 5. Combining with `piaa_ext` (mix-and-match guide)

| `modules_a` component | Where it plugs into `piaa_ext` | Expected interaction |
|---|---|---|
| `shared_cls.py` | Wherever `piaa_ext` runs vanilla CLIP B/16 for [CLS]: `extract.py` (`cache/cls`), the crop [CLS] in `multiscale_final.py` | **Pure saving.** −35.1 GFLOPs per view, identical mAP. Every crop's [CLS] costs 2.9 instead of 35.1 GFLOPs (30 crops: −0.97 TFLOPs per image). No effect on the L/14, EVA02 or SigLIP2 ensemble. |
| `batch_fix.py` | Equivalent to `visual.batch_fix = True` | Use one; mAP equal within ±0.03 |
| `diversity_cap.py` | `piaa_ext.pvcl.Stage1Accumulator` keeps only K = 512 candidates and no image index. Use `modules_a.pvcl.Stage1` (2048 candidates + source index), then `diversity_cap.select`, then `piaa_ext.pvcl.finish_pvcl` | **Orthogonal** to text, cross-image and [CLS]-ensemble ideas (bank side). Should replace the bank at every crop of the multi-scale pipeline; the crop banks stay unchanged. |
| `context_sub.py` / `dh_pvcl.py` | T1 is the same idea, but `explore/context_sub.py` subtracts on the cached *L2-normalised* patches, while `context_sub.py` uses *raw* tokens before normalisation (the numbers here). DH-PVCL = T1's head + a cap-2 raw head, late-fused. | On top of T1, add only the cap-2 raw head. Measured here: +0.4 to +0.7 over T1 alone on every dataset (row 4 vs row 2), and NUS no longer drops. |
| `views.py` native / squash / `nat_tiles` | `piaa_ext.multiscale.BIG` crops a 672 centre square, so all 30 grid crops share the blind spot | Re-cut the grid from a native-aspect or squashed full frame (e.g. a native-aspect 3×4 grid). Expected: recovers most hidden positives (COCO hidden-positive AP 19 → 39 here) for about +1 to +2 COCO, +0.5 to +0.9 VOC, ~0 NUS. **Directly additive with every other `piaa_ext` idea.** |
| view max fusion (`fusion.fuse_views`) | `multiscale_final` pmax arrays [N, V, C]: currently mean over scales | Try max over crops for object datasets (here +0.73 COCO at 5 views), mean for NUS. The crop axis overlaps with zoom tiles: **choose one crop set, do not stack.** |
| local [CLS] (`fusion.cls_branch`) | `piaa_ext` local [CLS] = `(global + max crop [CLS]) / 2` | Here, the max-type tile [CLS] lost and the mean won. Worth one check in the 30-crop setting (the outcome may differ with 30 crops and the [CLS] ensemble). |
| (theirs) LLM class descriptions, k-NN propagation, global PVCL, [CLS] ensemble | text side, cross-image, other backbones | **Orthogonal** to every `modules_a` component; expected to stack. Their own ablation shows they are not additive *with each other*. |
| (teammate 2) higher input resolution / more patches | same axis as `views.native` | **Overlaps.** Native aspect adds patches along the long side while keeping CLIP's 224 patch scale. A single high-resolution pass leaves the training scale (teammate 1: crops beat a 672 single pass by 5.8 to 7.5 at equal compute). Prefer native-aspect views or tiles to upscaling. |

**Suggested first exploration:** the [CLS] ensemble + LLM descriptions + k-NN / global PVCL (piaa_ext), plus DH-PVCL banks, plus full-frame (native-aspect) crops with the shared-trunk [CLS] (modules_a). Run each pairwise addition on the COCO train hold-out before one test evaluation.

**Integration caveats:**
- `piaa_ext` caches L2-normalised patch features; `dh_pvcl` / `context_sub` need raw tokens (re-extract, or encode live as `runner.py` does).
- Different B0s: `piaa_ext` picks temperatures on train (92.73 / 92.35 / 73.54 / 50.64), while `modules_a` uses the paper's (92.75 / 92.31 / 73.17 / 50.69). Compare Δs only against the matching B0.
- Native-aspect views need an encoder that interpolates position embeddings. SC-CLIP does (`interpolate_pos_encoding`); check before applying them to EVA02 or SigLIP2.
- The 2×3 native tiles leave gaps when the aspect ratio is above 1.5 (the starts are evenly spaced), and aspect is capped at 2.5. A denser grid there is an untested refinement.
