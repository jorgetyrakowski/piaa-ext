# Experiment journal

Each entry: date · task · what was done · result (numbers) · next step. Newest first.

## Entries

### 2026-11-29 · Teammate idea: context subtraction, independent re-check (`explore/context_sub.py` → `results/context_sub.json`)
Idea (teammate): PIAA's false positives come from context (e.g. "handbag" when a person is present). Every patch becomes `normalize(x − β·mean_patches(x))`, both for the PVCL bank and at test time; the [CLS] branch is unchanged. Our check: single-scale batch-fixed SC-CLIP cache, authors' learn T, β ∈ {0, .1, .2, .3, .4, .5, .7} and fusion temps chosen on train, paired bootstrap vs β = 0 (β = 0 reproduces 92.75 / 92.32 / 73.57 / 50.70 exactly).

| | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| Bank + test (chosen β) | **+0.27** [0.13, 0.40] (β .5) | **+0.28** [0.17, 0.40] (β .5) | **+0.65** [0.57, 0.72] (β .4) | +0.03 [−0.05, 0.10] (β .1) |
| Test only (chosen β) | +0.13 [0.04, 0.21] | +0.16 [0.06, 0.26] | +0.45 [0.40, 0.48] | −0.06 [−0.10, −0.02] |
| Teammate's report | +0.38 | +0.43 | +1.11 | +0.12 |

- **Confirmed positive on VOC and COCO, null on NUS.** Our deltas are smaller than the teammate's; their baseline / β selection is not yet known (possibly the un-fixed code).
- On VOC the patch-only mAP *drops* (91.60 → 91.18) while the fused score rises: the gain is in how the patch branch complements [CLS], not a better patch classifier.
- NUS gets worse as β grows (patch-only 44.78 → 42.19 at β .7). Many NUS labels *are* context (sky, grass, water, clouds), so subtracting the mean removes the label itself.
- Next: wait for the teammate's answers (β selection, baseline); test on top of the other individual ideas if needed.

### 2026-11-29 · Individual contributions on one baseline + new individual ideas N1–N4 (`explore/individual.py`, `explore/descriptions.py`, `explore/new_ideas.py`, `explore/bigger_pool.py`)
Goal: measure each improvement **individually**, not the combination. Every idea is added ALONE to the same baseline B0, with its knobs chosen on train and a paired bootstrap (95% CI) vs B0. B0 = PIAA single-scale, batch-fixed; learn T and (Tp, Tc) chosen on train. B0 test mAP: 92.73 / 92.35 / 73.54 / 50.64. N1 and N4 use the authors'-T baseline instead (92.75 / 92.32 / 73.57 / 50.70).

| Idea, alone on PIAA | VOC07 | VOC12 | COCO | NUS | Extra cost |
|---|---|---|---|---|---|
| multi-scale patches (30 crops) | +1.36 [1.13, 1.58] | +1.50 [1.26, 1.73] | **+4.95** [4.78, 5.11] | +1.30 [1.05, 1.51] | 30× B/16 passes |
| local [CLS] (B/16 on the crops) | +0.56 [0.39, 0.75] | +0.37 [0.23, 0.53] | +1.62 [1.53, 1.71] | +0.73 [0.47, 1.00] | crops |
| [CLS] ensemble (L/14, EVA02-L, SigLIP2) | **+1.56** [1.29, 1.84] | **+1.63** [1.40, 1.89] | +4.43 [4.24, 4.60] | **+2.94** [2.50, 3.28] | 3 extra models |
| prompt templates (single / scene) | +0.04 (ns) | +0.04 (ns) | −0.03 (ns) | +0.60 [0.34, 0.81] | none |
| **N1 LLM class descriptions (CuPL-style)** | +0.22 [0.13, 0.31] | +0.25 [0.18, 0.32] | **+0.92** [0.83, 1.00] | +0.83 [0.50, 1.10] | none |
| I1 k-NN propagation of the fused scores (B/16) | +0.17 [0.08, 0.26] | +0.14 [0.07, 0.21] | +0.36 [0.32, 0.40] | **+1.75** [1.37, 1.96] | k-NN search |
| N2 propagation of the [CLS] branch only (B/16) | +0.17 [0.09, 0.26] | +0.18 [0.09, 0.26] | +0.36 [0.30, 0.43] | +1.54 [1.21, 1.73] | k-NN search |
| I2 global prototypes (B/16) | +0.16 [0.06, 0.27] | +0.12 [0.05, 0.19] | +0.25 [0.23, 0.28] | +1.04 [0.80, 1.28] | none |
| I1 + I2 (B/16) | +0.20 [0.09, 0.33] | +0.11 [0.01, 0.22] | +0.44 [0.39, 0.48] | +1.87 [1.49, 2.10] | k-NN search |
| N3 per-class prior correction (unlabeled class means) | 0.00 | −0.03 | +0.02 | 0.00 | none — **null** |
| N4 bigger unlabeled pool (VOC + COCO train, K 512–2048) | −0.15 to −0.01 | −0.16 to −0.04 | – | – | **negative** |

**N1, LLM-written class descriptions** (`explore/class_descriptions.py`: 3 visual sentences per class for all 181 classes, written by an LLM, Claude). The text enters PIAA in two places: PVCL (Stage-I assignment and GDA initial means) and the [CLS] branch. Each place takes "single" / "desc" / "mix" (mean of both), 9 combinations chosen on train.
- Best in the [CLS] branch: "mix". Raw [CLS] mAP rises 80.15 → 83.18 (VOC07), 54.60 → 60.30 (COCO, "desc" alone 61.81) and 39.87 → 42.50 (NUS).
- In PVCL, descriptions help COCO and NUS (patch-only +0.28 / +0.65) and slightly hurt VOC.
- **The best free individual idea on COCO.** Significant on all 4 datasets.

**N2:** propagating the [CLS] branch before the fusion is as good as I1, which propagates the fused scores. Propagating the patch branch alone is weaker except on NUS. There is no gain beyond I1.

**N3 (null):** subtracting each class's mean score over the unlabeled pool before the softmax does nothing; the train selection picks β ≈ 0.

**N4 (negative):** 16× more unlabeled images (COCO train, labels unused) does not help VOC's PVCL. Larger K recovers it only to ≈ 0. **PVCL is not limited by the amount of unlabeled data.** The VOC-only bank is already 99.6% image-pure, and COCO adds out-of-distribution patches.

Ranking of individual contributions:
- **With extra compute or models:** multi-scale (COCO +5) ≈ [CLS] ensemble (NUS +2.9).
- **Free ideas:** N1 descriptions (COCO +0.9, NUS +0.8), I1 propagation (NUS +1.75), I2 prototypes (NUS +1.0), local [CLS].

### 2026-11-29 · Plan v5 round 2: local SigLIP2 [CLS] (I5) + factorial of the new ideas, measured individually (`explore/final_v2.py`, `explore/piaa_crossimg.py` → `results/final_v2*.json`, `results/piaa_crossimg_b16.json`)
Ideas measured:
- **I5, local SigLIP2 [CLS]** (`piaa_ext/siglip_local.py`): global + 2×2 crops of a 2R centre crop, 5 SO400M passes per image (~90 img/s on the 4090). The local score is `(cached global + max over crops)/2`, or with weights 2:1. SigLIP2 [CLS]-only on VOC07 goes from 88.77 to 90.09.
- **I1, propagation:** inductive, over the unlabeled train pool, with SigLIP2 neighbours.
- **I2, global prototypes.**

Each subset of {I5, I1, I2} gets its own config chosen on train, and the "off" setting is in every grid. Δ is test mAP vs the current best, with a paired-bootstrap 95% CI.

| Subset on our pipeline | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| current best | 95.14 | 94.99 | 81.87 | 54.89 |
| I5 local SigLIP2 | +0.12 [0.03, 0.19] | 0.00 | +0.14 [0.05, 0.24] | +0.12 [−0.02, 0.20] |
| I1 propagation | +0.02 [−0.02, 0.06] | 0.00 | +0.26 [0.22, 0.29] | **+0.71** [0.53, 0.94] |
| I2 global prototypes | +0.08 [0.04, 0.12] | +0.01 | +0.21 [0.19, 0.24] | +0.23 [0.04, 0.41] |
| I1+I2 | +0.04 | 0.00 | **+0.29** [0.26, 0.33] | +0.71 |
| I5+I2 | **+0.19** [0.10, 0.28] | +0.01 | +0.15 | +0.37 |
| I5+I1 | +0.13 | 0.00 | +0.18 | +0.81 |
| I5+I1+I2 | +0.17 | 0.00 | +0.18 | **+0.81** [0.61, 1.04] |
| **v2 = subset with the best train mAP** | **95.34** (I5+I2) | **95.01** (I2) | **82.16** (I1+I2) | **55.70** (all) |

The same ideas applied to upstream PIAA alone (batch-fixed reproduction, authors' temperatures; Δ vs PIAA):

| On upstream PIAA | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| PIAA | 92.73 | 92.30 | 73.19 | 50.70 |
| + I1, B/16 embedding (no extra model) | +0.26 [0.15, 0.37] | +0.20 [0.09, 0.32] | +0.50 [0.45, 0.54] | +1.67 [1.28, 1.87] |
| + I2, B/16 embedding | +0.27 [0.16, 0.38] | +0.24 [0.15, 0.36] | +0.50 [0.47, 0.53] | +0.98 [0.75, 1.20] |
| + I1+I2, B/16 embedding | **+0.30** [0.17, 0.43] | **+0.20** [0.07, 0.33] | **+0.70** [0.64, 0.76] | **+1.81** [1.43, 2.05] |
| + I1, SigLIP2 embedding | +0.67 | +0.68 | +2.05 | +2.38 |
| + I2, SigLIP2 embedding | +0.70 | +0.81 | +2.26 | +1.72 |
| + I1+I2, SigLIP2 embedding | +0.80 [0.60, 1.01] | +0.69 | +2.43 [2.30, 2.57] | +2.50 [2.12, 2.77] |

Conclusions:
- **The cross-image ideas I1 and I2 are genuine, label-free contributions to PIAA.** With nothing beyond PIAA's own B/16 CLIP they add +0.2 to +1.8, all significant, and the largest gain is on NUS.
- With a stronger embedding (SigLIP2) the gains grow to +0.7 to +2.5. Part of that is the stronger model itself.
- On our pipeline the gains shrink to +0.0 to +0.8. That pipeline already fuses SigLIP2 / EVA [CLS], which carries the same global-similarity information. The overlap is largest on VOC, which is saturated.
- **I5 (local SigLIP2): small positive**, +0.12 to +0.14 on VOC07 and COCO, at a cost of 5 extra SO400M passes per image. On COCO it is not additive with I1/I2.
- **New best (v2), per-dataset subset chosen on train: 95.34 / 95.01 / 82.16 / 55.70.** Against upstream PIAA that is +2.61 / +2.71 / +8.97 / +5.00.
- Bug fixed along the way: importing `explore/cls_siglip.py` runs it (top-level code) and had overwritten `results/cls_siglip.json`. The file was restored from git, and the import was removed.

### 2026-11-29 · Plan v5 round 1: cross-image ideas (I1, I2) and Stage-I selection (I3)
Plan v5 goal: new ideas beyond crops/backbones. Everything we had tried works one image at a time; PIAA uses the unlabeled train pool only to fit the patch classifier. Round 1 exploits structure *across* images and the bank selection. All numbers are test mAP with every knob chosen on train labels.

**I1 Label propagation across images, ZLaP-style, on top of our final pipeline** (`explore/graph_prop.py` → `results/graph_prop.json`). The final per-class scores of an image are mixed with those of its k nearest images in a global embedding space: `s' = (1−a)s + a·Σ w_j s_j`. Inductive: neighbours come from the unlabeled train pool, and train selection is leave-one-out. Transductive: test–test graph, plus iterative manifold ranking. Grid: k ≤ 200, a ≤ 0.7, softmax/uniform weights, embeddings SigLIP2 / EVA02-L / B/16 / SigLIP2+EVA.

| | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| current best | 95.14 | 94.99 | 81.87 | 54.89 |
| inductive (train pool) | 95.15 | 95.00 | **82.13** | **55.59** |
| transductive (test graph) | 95.14 | 95.00 | 82.15 | 55.63 |
| manifold ranking (transductive) | 95.14 | 95.00 | 82.13 | 55.72 |

- Small positive on NUS (+0.70) and COCO (+0.26), null on VOC (saturated).
- Inductive ≈ transductive, so the test set is not needed as a pool.
- SigLIP2 is always the best neighbour space.

**I2 Global PVCL: label-free visual prototypes for the [CLS] branch** (`explore/global_pvcl.py` → `results/global_pvcl*.json`). Per class, the top-K unlabeled train images by a label-free score (zero-shot cosine or our final score) form a bank. A prototype (mean) or shared-covariance GDA is fitted on it, and `(1−λ)·final + λ·softmax(Tv·v)`.

| | VOC07 | COCO | NUS |
|---|---|---|---|
| current best | 95.14 | 81.87 | 54.89 |
| + global prototypes (SigLIP2, bank = final score, K=256) | 95.21 | 82.08 | 55.12 |

- Small positive (+0.07 / +0.21 / +0.23).
- The visual classifiers alone are far weaker than the text zero-shot: VOC07 70–88 vs 88.8 for SigLIP2 text. Multi-label banks mix co-occurring classes into each prototype.
- Uncentred LDA is degenerate (≈ chance); centring fixes it, but it still does not beat the prototypes in the fusion.

**I3 Stage-I selection: contrastive criteria (teammates' idea 2) and a cross-model image prior** (`explore/stage1_contrast.py` → `results/stage1_contrast.json`). Single-scale; Stage II/III unchanged at the authors' learn T. The "entropy" row reproduces the authors exactly. Image purity = fraction of bank patches whose image carries the class (train labels, diagnostic only).

| Stage-I rule | VOC07 purity / PIAA | COCO purity / PIAA | NUS purity / PIAA |
|---|---|---|---|
| entropy (authors) | 0.996 / 92.75 | 0.980 / 73.57 | **0.651** / 50.70 |
| contrastive margin (top-1 − top-2) | 0.995 / 92.51 | 0.974 / 73.67 | 0.630 / 50.15 |
| class-relative z-score ("contrastive class prior") | 0.993 / 92.49 | 0.967 / **73.78** | 0.634 / 50.53 |
| entropy, class must be in the image's SigLIP2 top-2 | 0.998 / 92.74 | 0.984 / 73.60 | 0.670 / **50.89** |
| entropy, SigLIP2 top-3 | 0.998 / 92.77 | 0.982 / 73.61 | 0.663 / 50.80 |
| entropy, SigLIP2 top-5 | 0.996 / 92.75 | 0.982 / 73.58 | 0.657 / 50.78 |
| margin, SigLIP2 top-3 | 0.997 / 92.50 | 0.979 / 73.73 | 0.641 / 50.24 |

- **Contrastive criteria: mixed.** COCO gains +0.1 / +0.2; VOC07 loses −0.25 and NUS −0.2 / −0.55.
- **Image prior: small positive and consistent.** NUS +0.19, patch-only +0.65 (44.78 → 45.43); VOC and COCO ±0.03.
- **New finding:** the NUS bank is only 65% image-pure, against 98–99.6% on COCO and VOC. That is where PVCL loses most. A stricter / ensemble prior is queued (`c3b`).
- Next: I3b (top-1 and SigLIP2+EVA prior), then I5 (local SigLIP2 [CLS], 2×2 crops, queued for all 4 datasets).

### 2026-11-29 · Idea 3: temperature-free rank-based Stage II — mixed (`explore/stage2_rank.py` → `results/stage2_rank.json`)
- Background: a teammate proposed (1) a tree search for Stage I (SAM2Long-style), (2) a contrastive class prior and (3) modifying Stage II/III. Only (3) was tested, as the most promising given our findings.
- Method: replace `q >= mean+std` of softmax(T·GDA), which needs a hidden per-dataset T, with a per-class top-x% of Stage-I patches ranked by the GDA logit margin (top-1 minus top-2). Re-estimate with uniform weights. Single-scale; fusion temperatures chosen on train.
- Results (test):

| x (kept) | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| authors (hidden T) | 92.75 | 92.32 | 73.57 | 50.70 |
| 10% | 90.20 | 88.90 | 73.56 | 49.13 |
| 20% | 91.36 | 90.35 | 73.95 | 50.12 |
| 35% | 92.16 | 91.70 | 73.99 | 50.32 |
| **50% (shared x chosen on pooled train)** | 92.42 | 92.16 | **74.03** | 50.41 |
| 75% | 92.55 | 92.14 | 73.18 | 50.59 |
| 100% (no purification) | 92.75 | 92.32 | 72.71 | 50.74 |

- **Mixed:**
  - One shared, interpretable knob replaces the hidden per-dataset T at a small cost on VOC07 / VOC12 / NUS (−0.33 / −0.16 / −0.29), with a gain on COCO (+0.46).
  - VOC and NUS still prefer no purification and COCO prefers ~50%, so the cross-dataset conflict persists but is smaller.
- Ideas (1) and (2) not tested. Expected value is low for (1): there is no label-free objective to score tree branches, and the bank is already 92% pure. (2) is a cheap follow-up: Stage-I selection by contrastive text margin instead of entropy.

### 2026-11-29 · Documentation for the team + handoff
- `report/team_report.tex` / `.pdf`: 8-page LaTeX report in English.
  - Contents: TL;DR, background/protocol, reproduction and findings about the paper, method (TikZ Figure 1), main results, analyses (additivity, equal compute, small objects, generality, backbones, bank purity), what did not work (negative / mixed / marginal), limitations.
  - Copy in `results/pdf/PIAA_team_report.pdf`.

### 2026-11-28 · N3 Patch-level selective softmax (LoCo-style, hand-written compatibility graph) ❌ (`explore/sel_patch.py`)
- VOC07 single-scale on PVCL GDA logits. Each class competes only with "incompatible" classes; compatible pairs are rider/vehicle, objects on furniture, pets on sofas, etc.
- Results:
  - plain softmax: test **92.75**;
  - selective softmax: test **91.48**.
- With the PVCL classifier, full competition between classes helps, consistent with our earlier image-level selective-softmax result.

### 2026-11-28 · Status: idea bank exhausted
- Done: N1 (joint config with SigLIP2), N3 (negative), N4 (generality, positive), N5 (neutral/negative), N6 (partial).
- N2 (SigLIP2 dense patches) skipped. SigLIP2 has no [CLS] token and uses a MAP attention-pooling head, so per-patch projection needs re-implementing that head per token. The analogous EVA02 dense attempt (A3b) was negative, so the expected value is low.
- Main deliverables are up to date: `results/REPORT_DRAFT.md`, `results/TABLES.md` (Tables 1–14), `results/SUMMARY.md` and the figures.

### 2026-11-28 · N5 PVCL++ variants (`explore/pvcl_pp.py`) — neutral / negative
- Single-scale, cached features, temperatures chosen on train.

| Variant | VOC07 PIAA (patch-only) | COCO PIAA (patch-only) |
|---|---|---|
| base PVCL | 92.75 (91.60) | **73.58** (70.27) |
| + background class (high-entropy patches) | 92.83 (91.63) | 72.48 (71.01) |
| text-prior means (τ = 0.25·n) | 92.72 (91.61) | 72.22 (71.02) |
| 2 prototypes per class | 92.80 (91.65) | 72.40 (70.59) |

- On VOC07 everything stays within ±0.1.
- On COCO the patch branch alone improves by up to +0.7, but the fusion gets worse and the chosen temperatures sit on the grid border (800, 10): the calibration/scale problem again. Note that these variants skip the Stage-II purification that the COCO base uses.
- Not pursued further.

### 2026-11-28 · N4 Generality across dense front-ends (paper Table 3) ✅ (`explore/generality_eval.py`, `results/generality_*.json`)
- Same protocol for every front-end: prompts, learn T, Tp and Tc chosen on train.
- Single-scale = view0 patches + global CLS. Multi-scale = 14 views (30 for SC-CLIP) + local CLS.

| Front-end | VOC07 single → multi | COCO single → multi | Paper (VOC07 / COCO) |
|---|---|---|---|
| SC-CLIP (30 views) | 92.77 → **94.43** (+1.7) | 73.51 → **79.11** (+5.6) | 92.5 / 73.2 |
| SCLIP (14 views) | 92.22 → **93.84** (+1.6) | 74.19 → **78.23** (+4.0) | 91.7 / 73.0 |
| ITACLIP (14 views) | 92.54 → **94.00** (+1.5) | 75.35 → **79.07** (+3.7) | 92.3 / 74.6 |

- The multi-scale patch branch + local CLS improves all three front-ends by a similar margin. This answers reviewer J6JJ's generality concern for the dense front-end.
- Our single-scale numbers reproduce or slightly exceed the paper's Table 3 for each front-end, since temperatures are chosen on train.

### 2026-11-28 · N4 Generality: SCLIP front-end (`explore/generality_eval.py` → `results/generality_sclip.json`) ✅
- 14 views (1+2×2+3×3). Prompts, learn T, Tp and Tc chosen on train.

| SCLIP | Single-scale (view0 + global CLS) | + local CLS | Multi-scale (14 views) | Paper SCLIP+PIAA |
|---|---|---|---|---|
| VOC07 | 92.22 | 92.84 | **93.84** (+1.6) | 91.7 |
| COCO | 74.19 | 75.37 | **78.23** (+4.0) | 73.0 |

- Gains are of the same order as with SC-CLIP (+1.5 / +4.4), so the multi-scale patch branch is not SC-CLIP-specific.
- Infra:
  - Two runs of the generality job were killed by systemd-oomd while writing 16 GB feature memmaps. Only the capped scope died; the session survived.
  - Fix: periodic flush + `madvise(MADV_DONTNEED)` of the memmaps in `extract.py`, plus fewer DataLoader workers. The ITACLIP retry is queued (job b1).
  - Also fixed `final_eval.py` for runs without VOC07.

### 2026-11-28 · N6 Label-free per-dataset temperatures for the joint config (`explore/joint_autot.py` → `results/joint_autot.json`) — partial
- Tp = κp/σp(ds), Tc = κc/σc(ds); σ = mean cross-class std of each branch on the *unlabeled* train split.
- κ is shared and chosen on the pooled train splits: (κp, κc) = (0.25, 1). It is stable when the κ grid is widened.
- The other components come from the N1 joint config (scene prompts, learn T=100, mean_g, CLS weights 0.25 / 0 / 0.25 / 0.5).

| | Auto-T joint | Plain joint (N1) | Own config |
|---|---|---|---|
| VOC07 | **95.21** (Tp=105, Tc=41) | 93.39 | 95.14 |
| VOC12 | **94.91** (Tp=94, Tc=40) | 92.94 | 94.99 |
| COCO | 76.44 (Tp=151, Tc=50) | 79.61 | 81.87 |
| NUS | 53.71 (Tp=3676, Tc=52) | 54.90 | 54.89 |

- σ-normalised temperatures remove the VOC/NUS temperature conflict: VOC matches its own config with no per-dataset tuning.
- COCO still conflicts through the **Stage-II learn T**: COCO needs purification (0.1) and VOC needs none (100). No single value serves both.
- Mean over datasets: 80.07 (auto-T) vs 80.21 (plain joint), so no overall win.
- Conclusion: partial. The remaining cross-dataset conflict is the Stage-II T, which confirms the earlier finding that it is a hidden calibration knob.

### 2026-11-28 · N1 Joint single config including the SigLIP2 CLS (`explore/final_cls_ens4.py` → `results/final_cls_ens4.json`)
- Full grid over prompts × learn T × patch aggregation × 4-way CLS weights × (Tp, Tc), all chosen on train.
- Own-train results are confirmed: 95.14 / 94.99 / 81.87 / 54.89.
- **Joint config** (scene prompts, T=100, mean_g, CLS weights 0.25 / 0 / 0.25 / 0.5, Tp=400, Tc=10):

| | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| Joint config | 93.39 | 92.94 | 79.61 | 54.90 |
| Paper | 92.5 | 92.2 | 73.2 | 50.6 |

- The joint config still beats the paper on all four. VOC loses ~1.8 vs its own config because the shared temperatures are the NUS-friendly ones.
- Next (N6): label-free per-dataset temperatures T = κ/σ, with σ measured on unlabeled train and κ shared (`explore/joint_autot.py`).

### 2026-11-28 · Translation of all written artifacts to English
- All files, figures, the journal and commits are now in English.
- Translated files:
  - `results/JOURNAL.md`, `results/SUMMARY.md`, `results/TABLES.md`, `results/REPORT_DRAFT.md`;
  - `notes/related_work.md`, `README.md`, `ANALYSIS.md`.
- Regenerated `results/fig_pipeline.png` with English text.

### 2026-11-28 · Figures for the presentation
- `results/fig_temps.png` (`explore/fig_temps.py`): Tc×Tp heatmaps on test, for illustration only.
  - mAP ranges: VOC07 90.5–92.8, COCO 64.5–73.6, NUS 42.0–50.7.
  - On NUS the authors' choice is the best cell; the VOC choice gives 44.9.
- `results/fig_pipeline.png` (`explore/fig_pipeline.py`): pipeline diagram (PIAA vs our extensions).

### 2026-11-28 · Bootstrap of the final pipeline with SigLIP2 CLS (`results/bootstrap_siglip.json`)

| | mAP | Δ vs upstream PIAA [95% CI] |
|---|---|---|
| VOC07 | 95.14 | +2.41 [+2.08, +2.77] |
| VOC12 | 94.99 | +2.69 [+2.40, +3.00] |
| COCO | 81.87 | +8.67 [+8.44, +8.85] |
| NUS | 54.89 | +4.19 [+3.73, +4.56] |

- Honest reference, SigLIP2 zero-shot CLS alone: 88.77 / 88.61 / 67.48 / 44.23. The multi-scale patch branch adds +6.4 / +6.4 / +14.4 / +10.7 over the best CLS alone.

### 2026-11-28 · SigLIP2-SO400M/14 CLS ✅ new best (`piaa_ext/eva_cls.py`, `explore/cls_siglip.py` → `results/cls_siglip.json`)
- CLS alone (test, raw cosine):

| | VOC07 | VOC12 | COCO | NUS |
|---|---|---|---|---|
| B/16 local | 86.86 | 84.73 | 62.35 | **44.52** |
| L/14 | 79.21 | 78.92 | 55.44 | 38.54 |
| EVA02-L/14 | 83.23 | 83.40 | 61.32 | 42.51 |
| **SigLIP2** | **88.77** | **88.61** | **67.48** | 44.23 |

- Final pipeline: multi-scale B/16 patches with the previous per-dataset config; CLS weights and temperatures chosen on train.

| | Previous best | With SigLIP2 | CLS weights chosen (B/16, L/14, EVA, SigLIP2) |
|---|---|---|---|
| VOC07 | 94.78 | **95.14** | (0, 0, 0, 1) |
| VOC12 | 94.70 | **94.99** | (0, 0, 0, 1) |
| COCO | 80.99 | **81.87** | (0.25, 0, 0.25, 0.5) |
| NUS | 54.36 | **54.89** | (0.2, 0.2, 0.3, 0.3) |

- SigLIP's sigmoid loss (an independent score per class) suits multi-label recognition. On NUS the ensemble still beats any single CLS.

### 2026-11-28 · A3b EVA02-CLIP B/16 dense features (ClearCLIP last block: q-q, no residual, no FFN) ❌ for the patch branch
- Validation: the standard path reproduces open_clip `encode_image` (cos 1.0) and is batch-independent.
- VOC07 single-scale:

| Variant | patch-only | PIAA |
|---|---|---|
| EVA02-B/16 dense, EVA-B CLS | 90.57 | 93.31 |
| EVA02-B/16 dense, EVA-L CLS | – | 93.30 |
| SC-CLIP, B/16 CLS | 91.60 | 92.75 |
| SC-CLIP, EVA-L CLS | – | 93.58 |

- → EVA patches with a plain ClearCLIP last block are less discriminative than SC-CLIP's. EVA's value is in its CLS, so SC-CLIP stays in the patch branch.

### 2026-11-28 · Patch × CLS ablation (`explore/ablation_patch_cls.py` → `results/ablation_patch_cls.json`) ✅
- Test mAP; prompts, learn T and temperatures chosen on train in every cell. Format: single-scale → multi-scale.

| CLS branch | VOC07 | COCO | NUS |
|---|---|---|---|
| B/16 global (PIAA) | 92.77 → 94.20 | 73.51 → 78.50 | 51.24 → 52.37 |
| B/16 global + local max | 93.32 → 94.43 | 75.26 → 79.11 | 51.87 → 52.07 |
| B/16 local + L/14 | 93.44 → 94.60 | 76.22 → 80.25 | 52.90 → 53.56 |
| EVA02-L/14 only | 93.58 → 94.78 | 76.61 → 80.72 | 52.39 → 53.36 |
| 3-way (0.25 / 0.25 / 0.5) | 93.50 → **94.82** | 76.98 → **80.99** | 53.34 → **54.36** |

- **The two improvements are additive and independent:**
  - multi-scale patches: +1.1–1.4 on VOC, +4–5 on COCO, +0.2–1.1 on NUS;
  - a strong CLS or CLS ensemble: +0.7 on VOC, +3.5 on COCO, +2.1 on NUS.
- Reading for the report: PIAA has two bottlenecks.
  - Local evidence for small objects: fixed by the crops.
  - Quality of the global CLS: fixed by a stronger CLS backbone.
  - The aggregation is not a bottleneck: the supervised ceiling is only +0.5 to +1.4.

### 2026-11-28 · Bootstrap of final + CLS ensemble (B/16, L/14, EVA02-L/14) vs upstream PIAA (`results/bootstrap_clsens.json`)

| | Own config | Δ [95% CI] | Single config | Δ [95% CI] |
|---|---|---|---|---|
| VOC07 | 94.78 | +2.04 [+1.73, +2.36] | 93.37 | +0.63 [+0.28, +1.00] |
| VOC12 | 94.70 | +2.40 [+2.12, +2.67] | 92.92 | +0.62 [+0.31, +0.94] |
| COCO | 80.99 | +7.80 [+7.61, +7.98] | 78.66 | +5.47 [+5.30, +5.66] |
| NUS | 54.36 | +3.66 [+3.27, +4.07] | 54.36 | +3.66 [+3.27, +4.05] |

### 2026-11-28 · A3 CLS ensemble with EVA02-CLIP ViT-L/14 (open_clip, merged2b) ✅ (`piaa_ext/eva_cls.py`, `explore/final_cls_ens.py`)
- CLS = wB·(global + local max of B/16) + wL·CLS_L14 + wE·CLS_EVA02L14. Patches: multi-scale B/16 (30 views).

| | Own config (own train) | Single (4 train) | Paper | Rebuttal PIAA + EVA02-L/14 |
|---|---|---|---|---|
| VOC07 | **94.78** (EVA CLS only) | 93.37 | 92.5 | 93.6 |
| VOC12 | **94.70** (EVA CLS only) | 92.92 | 92.2 | 93.7 |
| COCO | **80.99** (0.25 / 0.25 / 0.5) | 78.66 | 73.2 | 80.1 |
| NUS | **54.36** (0.25 / 0.25 / 0.5) | **54.36** | 50.6 | 49.8 |

- Single config: scene prompts, T=100, mean_g, CLS weights 0.25 / 0.25 / 0.5, Tp=400, Tc=10.
- Extra cost: one EVA02-L/14 forward (~455 img/s).
- We beat the rebuttal's best row on all four datasets using B/16 patches. **Multi-scale B/16 patches plus a strong CLS beat full PIAA on EVA02-L/14.**

### 2026-11-28 · B1 Equal compute, COCO ✅

| Variant | Throughput (SC-CLIP only) | COCO test |
|---|---|---|
| 224 | 642 img/s | 73.57 |
| 224 + flip | 621 img/s | 73.70 |
| 448, single pass | 192 img/s | 72.92 |
| 672, single pass | 53 img/s | **71.12** |
| 14 crops (full pipeline) | ~52 img/s | **76.92** (frozen config) / 78.64 (own) |

- → At equal throughput, crops beat the high-resolution single pass by **+5.8 to +7.5**. This answers the "it is just more compute" critique.
- Flip TTA gives +0.1.

### 2026-11-28 · B1 Equal-compute baselines, VOC07 (`explore/compute_matched.py`) ✅ key argument
- One SC-CLIP B/16 pass over the whole image at higher resolution (interpolated positional embeddings), with the single-scale PVCL classifier and temperatures chosen on train.

| Variant | Throughput (SC-CLIP only) | VOC07 test |
|---|---|---|
| 224 (original) | 1106 img/s | 92.75 |
| 224 + flip TTA | 567 img/s | 92.82 |
| 448, single pass (4× tokens) | 189 img/s | 92.64 |
| 672, single pass (9× tokens) | 54 img/s | 91.51 |
| **14 crops of 224** (full pipeline, both branches) | 52 img/s | **94.21** |

- → At the same cost, the 672 single pass is **worse** (CLIP is outside its training resolution), while crops gain +2.7.
- The multi-scale gain comes from **how** compute is spent, not only how much.

### 2026-11-28 · Bootstrap of final + L/14 CLS vs upstream PIAA (`results/bootstrap_l14cls.json`)

| | Own | Δ [95% CI] | Single | Δ [95% CI] |
|---|---|---|---|---|
| VOC07 | 94.60 | +1.86 [+1.57, +2.17] | 93.35 | +0.62 [+0.26, +0.98] |
| VOC12 | 94.23 | +1.92 [+1.67, +2.18] | 92.90 | +0.60 [+0.30, +0.92] |
| COCO | 80.25 | +7.06 [+6.86, +7.22] | 78.24 | +5.04 [+4.88, +5.21] |
| NUS | 53.56 | +2.86 [+2.44, +3.30] | 53.46 | +2.76 [+2.36, +3.20] |

- Every gain is significant, with both the per-dataset and the single config.

### 2026-11-28 · Final pipeline + global L/14 CLS, 4 datasets ✅ (`explore/final_l14cls.py` → `results/final_l14cls.json`)

| | Own config (own train) | Single config (4 train) | Paper | Previous B/16 final (own) |
|---|---|---|---|---|
| VOC07 | **94.60** | 93.35 | 92.5 | 94.43 |
| VOC12 | **94.23** | 92.90 | 92.2 | 93.89 |
| COCO | **80.25** | 78.24 | 73.2 | 79.11 |
| NUS | **53.56** | **53.46** | 50.6 | 52.37 |

- Single config: scene prompts, T=100, mean_g (30 views), CLS = 0.5·(B/16 global + local max) + 0.5·L/14 CLS, Tp=400, Tc=10.
- The L/14 CLS helps everywhere, most on NUS (+1.2) and COCO (+1.1).
- The single config also improves: COCO 77.32 → 78.24, NUS 51.79 → 53.46.

### 2026-11-28 · Multi-scale B/16 (final) + L/14 ✅ (`explore/ms_plus_l14.py`)
- Chosen on train.

| | B/16 final | + global L/14 CLS (v=0.5) | Also mixing single-scale L/14 patches (w < 1) |
|---|---|---|---|
| VOC07 | 94.43 | **94.60** | no help (94.53 / 94.40) |
| COCO | 79.11 | **80.25** | no help (80.19 / 79.62) |

- Configs:
  - VOC07: scene prompts, mean_g, CLS = 0.5·B/16 local + 0.5·L/14, (Tp, Tc) = (100, 40);
  - COCO: single prompt, max_all, same CLS mix, (200, 80).
- → The CLS branch is complementary across backbones; multi-scale B/16 patches already beat single-scale L/14 patches.
- **COCO 80.25 beats the rebuttal's best row (EVA02-CLIP L/14: 80.1).** Extra cost: one vanilla CLIP L/14 forward (~4.4× a B/16 forward).

### 2026-11-28 · Backbone ensemble B/16 + L/14, single-scale ➕ (`explore/backbone_ensemble.py`)
- p = w·p_B + (1−w)·p_L, CLS = v·c_B + (1−v)·c_L; everything chosen on train.

| | B/16 | L/14 | Ensemble (w=0.5, v=0.5) |
|---|---|---|---|
| VOC07 | 92.75 | 92.82 | **93.45** |
| COCO | 73.58 | 75.15 | **76.25** |

- Averaging only the CLS already helps: VOC07 93.12, COCO 75.40.
- Cost ~5.5× (B/16 + L/14). At a similar cost, 5-view multi-scale gives COCO 76.84 → **the backbones are complementary, but multi-scale is equal or better per unit of compute**.

### 2026-11-28 · A2b SC-CLIP feature propagation with DINOv2 affinity ❌ (`explore/dino_refine.py`)
- VOC07 single-scale, f' = (1−λ) f + λ A_dino f.

| λ | 0 (baseline) | 0.3 | 0.6 | 1.0 |
|---|---|---|---|---|
| test mAP | 92.75 | 92.62 | 92.38 | 92.00 |

- Monotonically worse: spatial propagation erases the small-object peaks that PIAA's gains rely on.
- **Front A2 (DINOv2) closed as negative.**

### 2026-11-28 · A1 L/14 on COCO, single-scale ➕
- SC-CLIP with scaled indices, config chosen on train (learnT=0.1, gdaT=500, Tp=200, Tc=80) → **75.15**, vs 73.58 with B/16 (+1.57).
- With the B/16 CLS it gives 74.37, so here the L/14 CLS does help.
- Patch-only reaches 73.71, vs ~70.2 with B/16.
- Context: in the rebuttal, **PIAA with CLIP ViT-L/14 gives 68.8** on COCO. Our SC-CLIP-L/14 with scaled indices is **+6.3** on the same CLIP.
- Open points:
  - the best Tp sits on the grid border (800) for some combinations; widen the grid;
  - multi-scale with L/14 costs ~14 × 4.5 ≈ 63× single-scale B/16. Try only 1+2×2 (5 views).

### 2026-11-28 · C1 PVCL bank purity on COCO train (`explore/bank_purity.py` → `results/bank_purity_coco.json`) ✅
- For every bank patch we check two things:
  - (a) whether its class is in the image labels;
  - (b) whether the patch centre falls inside a GT box of that class (224 center-crop frame).

| | Stage I (n=40960) | Stage II/III kept (n=6185, COCO T=0.01) |
|---|---|---|
| Class present | 98.0% | 99.3% |
| Inside a box | 92.1% (per-class mean 0.921) | 93.5% (per-class mean 0.937) |

- Worst classes: hair drier 0.37 (present 0.59), toaster 0.43 (0.48), snowboard 0.57, skis 0.58 (snow), kite 0.62 (sky), mouse 0.70, skateboard 0.78, sink 0.79.
- Perfect classes (1.00): elephant, zebra, keyboard, cat, sheep, broccoli, teddy bear, stop sign.
- Answers reviewers J6JJ, p6qp and cwBx:
  - the bank is mostly foreground;
  - errors concentrate in rare classes or classes confused with their context (skis/snowboard ↔ snow, kite ↔ sky);
  - Stage II barely improves purity (+1.4 pts) and discards 85% of the bank.
- Consistent with snowboard being the class that gains most from multi-scale (+20.8).

### 2026-11-28 · A2 ProxyCLIP-style (DINOv2 ViT-B/14 affinities on CLIP B/16 values, last block without residual/FFN) ❌ on VOC07
- `piaa_ext/backbones/proxy.py` (sanity bs=1 vs bs=8: min cos 0.997), evaluated with `explore/backbone_eval.py`.
- VOC07 single-scale, best config on train:
  - proxy: **92.61** (patch-only 89.90);
  - SC-CLIP: **92.75** (patch-only 91.60).
- Replacing the encoder loses SC-CLIP's improvements: the bank and the patches are less discriminative, even if localisation improves.
- Next (job 97): **A2b**, keep SC-CLIP and propagate its features with the DINOv2 affinity: f' = (1−λ) f + λ A f, λ ∈ {0.3, 0.6, 1}.

### 2026-11-28 · A1 SC-CLIP on ViT-L/14, VOC07 single-scale (`piaa_ext/l14.py`, `results/l14_voc07_*.json`)
- The SC-CLIP repo has no L/14 config (it reuses the B/16 indices). We tried:
  - "same" (8, 3, 3–10): best on train → test **91.50**;
  - "scaled" ×2 (17, 7, 7–21): **92.82** (learnT=100, gdaT=500, Tp=100, Tc=40).
- The patch branch alone improves (92.48 vs 91.60 with B/16), but the vanilla L/14 CLS is weaker for multi-label (79.21 vs 80.15 raw cosine). With the B/16 CLS it gives the same 92.82.
- → On VOC07, L/14 adds +0.07 over B/16 (92.75) for ~4.5× the compute. COCO queued (job 96), where the rebuttal shows the largest gain from big backbones.

### 2026-11-28 · Final combination, NUS ✅ + joint config over 4 datasets (`results/final_joint.json`)
- NUS, config chosen on its train: scene prompts, T=100, mean_g, **global** CLS, Tp=400, Tc=10 → **52.37** (paper 50.6).
- **Single config chosen on the 4 train splits:** scene prompts, T=100, mean_g of 30 views, CLS global + local max, Tp=400, Tc=10.

| | Single config | Paper |
|---|---|---|
| VOC07 | **93.34** | 92.5 |
| VOC12 | **92.88** | 92.2 |
| COCO | **77.32** | 73.2 |
| NUS | **51.79** | 50.6 |

- → One config beats the paper on all four datasets, even though the paper tunes its temperatures per dataset.

### 2026-11-28 · B2 Adaptive zoom, simulated on the 30-view caches (`explore/adaptive_zoom.py`, `logs/adaptive_zoom.log`) — modest
- Crops are chosen only from the GDA map of the global view (label-free).
- Aggregation: max over the global view + the chosen crops; CLS = (global + max)/2. Temperatures chosen on train.
- COCO test by number of local crops:

| Config | Crops | COCO test |
|---|---|---|
| global | 0 | 73.54 |
| fixed 2×2 | 4 | 77.21 |
| 2×2 + peak@3×3, m=2 | 6 | 77.58 (random 77.31) |
| 2×2 + peak@3×3, m=4 | 8 | 77.96 (random 77.65) |
| 2×2 + peak@3×3, m=8 | 12 | 78.56 (random 78.44) |
| 14 fixed views | 13 | 78.64 |
| 30 views | 29 | 79.11 |

- VOC07: 2×2 + peak@3×3 with m=2 gives 94.00 (random 93.90; fixed 2×2 93.83; 14 views 94.12).
- Selecting by evidence alone, without the 2×2 coverage, is much worse: COCO 74.7 with 4 crops.
- Conclusion: adaptive selection beats random by +0.1 to +0.3 but **does not change the compute/accuracy curve**, which is nearly linear in the number of crops. Coverage (2×2) is what matters. Negative with caveats.

### 2026-11-28 · H13 Self-trained PVCL with image-level pseudo-labels ❌
- `explore/selftrain_pvcl.py`, VOC07 single-scale (q=3%, k=3, K=2048), temperatures re-chosen on train.
- Round 0: test 92.75 (patch 91.60). Round 1: 92.49 (patch 89.59). Round 2: 92.24 (patch 88.67).
- A bank built from image-level pseudo-labels is worse than the text-entropy bank: it pulls in context patches and drifts.

### 2026-11-28 · Plan v4 (re-read paper and reviews + web search)
- From the rebuttal: PIAA with EVA02-CLIP ViT-L/14 gives 93.7 / 93.6 / 80.1 / 49.8. **The backbone is the biggest lever.**
- The rebuttal's "dynamic purification" is the Stage II we measured as inactive on VOC and NUS.
- New fronts:
  - A: architecture (SC-CLIP ViT-L/14; ProxyCLIP-style DINOv2 affinity refinement; EVA02).
  - B: equal compute (single-pass 448/672, TTA) and adaptive zoom.
  - C: bank purity with COCO boxes (requested by 3 reviewers).

### 2026-11-28 · Factorial ablation: where does the gain come from? (`explore/factorial.py`)
- Factors: scale (patch view0 vs multi-scale), local CLS, scene prompts and Stage-II T. Temperatures re-chosen on train for each combination; test reported.
- Mean marginal effect:

| Factor | VOC07 | VOC12 | COCO |
|---|---|---|---|
| Multi-scale in the patch branch | +0.94 | +0.95 | +4.44 |
| Local CLS (crops in the CLS branch) | +0.76 | +0.86 | +1.01 |
| Scene prompts | +0.27 | −0.02 | +0.14 |

- Step by step along the best path:
  - VOC07: 92.73 → +local CLS 93.29 → +multi-scale patches 94.36 → +scene 94.43.
  - COCO: 73.54 (single-scale, Stage-II T = 0.1) → 75.17 → 79.11.
- **Honest conclusion: over 90% of the gain comes from the crops** (more compute; an idea already in LoCo/CDUL/TagCLIP). The scale-independent parts add ≤ 0.3.
- User's question: "could the results really come from the scale?" → yes.
- Priority follow-up: an **equal-compute baseline** (PIAA with the full image at 672 in one pass, or with TTA) to separate "how much compute" from "how it is used".

### 2026-11-28 · Bootstrap of the final pipeline vs upstream PIAA (hidden per-dataset temperatures, batch fix)
- `explore/bootstrap_final.py` → `results/bootstrap_final_voc07_voc12_coco.json`

| | Own config (own train) | Δ [95% CI] | Joint | Δ [95% CI] |
|---|---|---|---|---|
| VOC07 | 94.43 | +1.69 [+1.40, +1.98] | 93.34 | +0.60 [+0.25, +0.96] |
| VOC12 | 93.89 | +1.59 [+1.33, +1.82] | 92.88 | +0.58 [+0.27, +0.90] |
| COCO | 79.11 | +5.92 [+5.76, +6.09] | 77.32 | +4.12 [+3.93, +4.30] |

- Every gain is significant, including the single config. NUS was still extracting.

### 2026-11-28 · Joint multi-scale config (VOC07 + VOC12 + COCO; `explore/final_joint.py` → `results/final_joint.json`)
- One config, Stage-II T included, chosen by minimising the mean regret over the train splits: scene prompts, T=100, mean_g (30 views), CLS (global + local max)/2, Tp=400, Tc=10.

| | Joint (test) | Own config (test) | Paper (per-dataset temperatures) |
|---|---|---|---|
| VOC07 | **93.34** | 94.43 | 92.5 |
| VOC12 | **92.88** | 93.89 | 92.2 |
| COCO | **77.32** | 79.11 | 73.2 |

- With **one config for all** we stay above the paper on all three. Grids cached in `results/grids/`.

### 2026-11-28 · Final combination, COCO ✅
- Config chosen on COCO train: single prompt, Stage-II T = 0.1, max_all of 30 views, CLS (global + local max)/2, Tp=200, Tc=80 → train 78.90, **test 79.11**.
  - Paper 73.2. Previously 78.64 with 14 views.
- Per-axis ablation (test):

| Axis | Results |
|---|---|
| Prompts | scene 78.97 · single 79.11 |
| Stage-II T | 100 → 77.87 · 0.1 → 79.11 |
| Patch aggregation | max_all 79.11 · mean_g 78.54 · view0 75.17 |
| CLS | global 78.50 |

- ⚠️ The frozen VOC07 config applied to COCO gives **71.73**.
  - It includes Stage-II T = 100 (no purification), which changes the GDA scale on COCO and breaks the fusion.
  - In the earlier frozen protocol (76.92), the Stage-II T was the authors' per-dataset value.
  - For the report: a "single config" only holds if the Stage-II T stays per dataset, or if one value is found that works for all. More evidence that it is another hidden knob.

### 2026-11-28 · Qualitative figure (`explore/fig_maps.py`)
- `results/fig_maps_coco_auto6.png`: 6 examples chosen **automatically**, one per small class: the positive whose rank improves most with multi-scale.
  - Each row shows the image with its GT box, the single-scale GDA map and the multi-scale max, on a shared colour scale.
- `results/fig_maps_coco.png`: a hand-picked subset of 4 for the report (cup, bottle, cell phone, fork). The multi-scale map lands on the GT box while the single-scale map stays flat.
- In the other 2 automatic examples (remote, mouse) the localisation is diffuse. Mention this for honesty.

### 2026-11-28 · Final combination, VOC12 ✅
- Config chosen on VOC12 train: single prompt, Stage-II T = 100, mean over scales, CLS (global + local max)/2, Tp=200, Tc=80 → train 93.47, **test 93.89**.
- With the frozen VOC07 config: **93.92**. Previously 93.74 with 14 views; single-scale baseline 92.33.
- Ablations repeat VOC07: purification −3.5, view0 −1.2, global CLS −0.04, prompts ±0.03.

### 2026-11-28 · Final combination, VOC07 ✅ (`explore/final_eval.py` → `results/final_eval_g1234.json`)
- Config chosen on VOC07 train: scene prompts, Stage-II T = 100 (no purification), mean over scales of 30 views, CLS (global + local max)/2, Tp=100, Tc=40 → train 94.31, **test 94.43**.
  - Previously 94.21 (14 views, one template). Single-scale baseline: 92.72.
- Per-axis ablation (test, temperatures re-chosen on train):

| Axis | Results |
|---|---|
| Prompts | scene 94.43 · single 94.36 |
| Stage-II T | 100 → 94.43 · 0.1 → 91.68 |
| Patch aggregation | mean_g 94.43 · max_all 94.16 · view0 93.32 |
| CLS aggregation | global + local max 94.43 · global 94.20 |

### 2026-11-28 · Joint config, single-scale (`explore/joint_cfg.py` → `results/joint_cfg.json`)
- One combination (Stage-II T, Tp, Tc) chosen by minimising the mean regret over the four train splits: (100, 400, 10).
- On test, vs each dataset's own train-chosen config:

| | Joint | Own (own train) | Config chosen on VOC07 train |
|---|---|---|---|
| VOC07 | 91.70 | 92.76 | 92.76 |
| VOC12 | 91.18 | 92.32 | 92.32 |
| COCO | 71.46 | 73.58 (Stage-II T = 0.1, Tp 200, Tc 80) | 66.04 |
| NUS | 50.70 | 50.70 = the authors' config | 46.84 |

- Conclusions:
  - At single scale there is no config that works for all: the best compromise loses 1–2 mAP per dataset.
  - **The authors' NUS temperatures match what NUS train selects**, so they probably did not choose them on test.
  - On COCO, train prefers Stage-II T = 0.1 (73.58 > 73.19).
- Decision: final results use "per-dataset config chosen on its own train".
- Final combination: 30 views + {single, scene} prompts × Stage-II T {100, 0.1}, all in one pass (`piaa_ext/multiscale_final.py`).

### 2026-11-28 · H2 closed ❌: PVCL with a crop-built bank does not help on COCO
- COCO test, same temperatures (100, 40):

| Variant | Default classifier | Crop-built bank |
|---|---|---|
| mean over scales | 76.92 | 76.89 |
| max_all | 77.86 | 77.74 |
| patch-only | 75.56 | 75.46 |

- Together with VOC07 (94.21 = 94.21): the GDA classifier learned on full images already generalises to crops. A crop-built bank adds no information.

### 2026-11-28 · Stage-II T sweep on COCO and NUS (single-scale; PIAA with Tp=100, Tc=40)

| Learn T | COCO retention | COCO patch | COCO PIAA (train/test) | NUS retention | NUS patch | NUS PIAA (train/test) |
|---|---|---|---|---|---|---|
| 100 / 500 (no purification) | 100% | 70.88 | 65.82 / 66.04 | 98.8% | 45.07 | 46.67 / 46.84 |
| 1 | 3.3% | 60.03 | 64.08 / 64.34 | 0.5% | 25.50 | 45.96 / 46.22 |
| 0.1 | 15.8% | 70.11 | 72.35 / 72.53 | 14.2% | 44.30 | **50.02 / 49.89** |
| 0.01 (COCO's) | 15.1% | 70.04 | 72.43 / 72.61 | 13.0% | 43.62 | 49.52 / 49.36 |

- Purification barely changes the patch branch alone (it even hurts it), but it **changes the fusion a lot**. It alters the scale of the GDA logits (fewer samples → a different covariance), and with it the effective Tp.
  - NUS with T=0.1: +3.4 on train with the frozen fusion.
  - COCO without purification: −6.6.
  - VOC with purification: −2.6.
- In practice, the authors' per-dataset learn T is **another hidden calibration knob**.

### 2026-11-28 · H5 Extra 4×4 grid (30 views: 1+4+9+16) ➕
- `PIAA_GRIDS=1,2,3,4 python -m piaa_ext.multiscale`; evaluation with `explore/ms_suffix_eval.py <ds> _g1234`.

| | 14 views | 30 views | Δ |
|---|---|---|---|
| VOC07, mean over scales (config chosen on VOC07 train, Tp=100/Tc=40) | train 94.09 / test 94.21 | train 94.24 / test **94.36** | +0.15 |
| COCO test, frozen config (100, 40): mean over scales | 76.92 | 77.64 | +0.72 |
| COCO test, frozen config (100, 40): max_all | 77.86 | 78.38 | +0.52 |
| COCO test, COCO-train temperatures (200, 80; chosen with 14 views): max_all | 78.64 | **79.11** | +0.47 |

- The last row is *exploratory*: the temperatures were not re-chosen with 30 views.
- Cost: 2.1× (COCO test: 1591 s vs 758 s).
- Conclusion: positive and consistent, with diminishing returns. View curve on VOC07: 1 → 93.13, 14 → 94.21, 30 → 94.36.

### 2026-11-28 · H2 PVCL with a bank built from multi-scale crops: VOC07 = null
- `piaa_ext/pvcl_ms.py --views all` + `multiscale --clf-suffix _msall`; evaluation with `explore/ms_suffix_eval.py`.
- VOC07, mean over scales of the per-crop max (Tp=100, Tc=40):
  - default classifier: train 94.09 / test **94.21**;
  - crop-built bank: train 94.15 / test **94.21**.
- view0 and max_all get slightly worse (−0.1).
- Open hypothesis: on COCO, with small objects, a crop bank might help → job 70 (COCO test, frozen VOC07 config).

### 2026-11-28 · Finding: Stage II (purification) is inactive on VOC and NUS at the authors' temperatures
- Bank retention after Stage II at each dataset's hidden learn T:

| | VOC07 (T=100) | VOC12 (T=100) | COCO (T=0.01) | NUS (T=500) |
|---|---|---|---|---|
| Bank retention | 100% | 100% | 15.1% | 98.8% |

- With T ≥ 1 the softmax saturates (q ≈ 1 over the whole bank), so the mean+std threshold drops nothing.
- Sweep on VOC07 (`explore/learn_temp.py`; PIAA with Tp=100, Tc=40):

| Learn T | Retention | PIAA train | PIAA test |
|---|---|---|---|
| 100 | 100% | 92.46 | 92.75 |
| 1 | 100% | 92.46 | 92.75 |
| 0.1 | 6% | 89.07 | 89.44 |
| 0.01 | 13% | 89.89 | 90.06 |

- → On VOC, the paper's purification **costs ~2.6 mAP** whenever it actually filters. The hidden "100" is equivalent to switching it off. Material for the reproducibility section.
- H10 (iterating Stage II/III): no effect on VOC for the same reason; at T=100 every round is identical.

### 2026-11-28 · H3 Prompt ensembles ➕ (small)
- `explore/prompts.py`, single-scale, PIAA with Tp=100 and Tc=40.
- Each dataset's train split picks the same templates: **"scene"** (6 templates such as "a photo containing {}").

| Templates | VOC07 train | VOC07 test | NUS train | NUS test |
|---|---|---|---|---|
| single ("a photo of a {}") | 92.46 | 92.75 | 46.67 | 46.84 |
| t7 (CLIP best-7) | 92.42 | 92.75 | 47.30 | 47.39 |
| t80 (CLIP ImageNet) | 92.26 | 92.61 | 47.14 | 47.18 |
| **scene** | **92.51** | **92.80** | **47.33** | **47.50** |

- Small gain: +0.66 on NUS and +0.05 on VOC. It helps both branches (NUS: patches +0.9, CLS +0.7).

### 2026-11-28 · Incident: oomd killed tmux (23:35) → memory-capped job queue
- systemd-oomd killed the whole tmux session because 3 jobs ran in parallel (13.3 of 15 GB).
- New rule: heavy jobs run only through `scripts/queue.sh`, one at a time, each with `MemoryMax=9G` in its own scope.

### 2026-11-28 · H1 Spatially aligned averaging (LoCo Eq. 8) ❌
- `piaa_ext/multiscale.py --aligned`, `explore/ms_aligned_eval.py`. Config chosen on VOC07 train (Tp=100, Tc=40 for every variant).

| Variant | VOC07 test | COCO test | COCO patch-only |
|---|---|---|---|
| mean over scales of the per-crop max (ours, frozen) | **94.21** | 76.92 | 75.56 |
| max14 | 94.13 | **77.86** | 75.89 |
| aligned, logit average | 94.14 | 76.45 | 74.50 |
| aligned, probability average | 94.14 | 76.58 | 74.69 |
| average (aligned, mean over scales) | 94.19 | 76.71 | 75.15 |

- Conclusion: with the GDA classifier, averaging across scales dilutes small-object evidence. The per-crop max is better.
- Design difference with LoCo, for the report: they apply selective softmax after the average; we take the per-crop max with PVCL.

### 2026-11-27 · H0 Multi-scale table closed + bootstrap ✅
- `explore/ms_select.py` with the 4 train splits → `results/ms_select.json`.
- `explore/bootstrap_ms.py` → `results/bootstrap_ms.json`.
- Δ measured against upstream PIAA with its hidden per-dataset temperatures.

| | Paper | MS frozen (VOC07 train) | Δ [95% CI] | MS per dataset (own train) | Δ [95% CI] |
|---|---|---|---|---|---|
| VOC07 | 92.5 | 94.21 | +1.48 [+1.23, +1.74] | 94.21 | +1.48 |
| VOC12 | 92.2 | 93.74 | +1.44 [+1.19, +1.67] | 93.74 (max14) | +1.44 [+1.16, +1.72] |
| COCO | 73.2 | 76.92 | +3.73 [+3.58, +3.88] | **78.64** (max14, Tp 200, Tc 80) | +5.45 [+5.29, +5.60] |
| NUS | 50.6 | 48.85 | **−1.86** [−2.34, −1.43] | **51.11** (single-scale patches + local CLS, Tp 400, Tc 20) | +0.41 [+0.10, +0.72] |

- Conclusion: with per-dataset selection on train (clean protocol), **we beat the paper on all four datasets**, all significant. With a single config NUS remains the weak spot (a temperature problem, H6).

### 2026-11-27 · H3 Prompt ensembles (partial, single-scale)
- VOC07: no effect on PIAA (92.75 → 92.80 with scene templates). The CLS alone gains ~+1.3.
- NUS: with CLIP's 7 "best" templates, PIAA(100,40) goes from 46.84 to 47.39 on test (+0.55), and from 46.67 to 47.30 on train.
- Bug: `scripts/ms_aligned.sh` waited for itself (`pgrep -f` matched its own parent shell). Relaunched without the wait.

### 2026-11-27 · Plan v2 (exploratory) + verified related work
- The research plan becomes an open loop with an idea bank.
- LoCo verified against the PDF (`notes/related_work.md`): VOC 93.0, COCO 76.6, NUS 45.3 (standalone, fixed temperature).
  - We win on all three with the frozen config.
  - Their idea still to test: spatially aligned averaging across scales (Eq. 8).
- Implemented `multiscale.py --aligned`, queued for VOC07 test/train and COCO test.

### 2026-11-27 · T3 COCO per-object-size analysis ✅
- `explore/coco_size.py` → `results/coco_size.json`.
- AP by the size of the largest instance of the class in the image (COCO thresholds), and by terciles of classes by median relative area.

| Method | mAP | small | medium | large | small / medium / large classes |
|---|---|---|---|---|---|
| PIAA upstream (per-dataset temperatures) | 73.19 | 20.39 | 55.86 | 81.57 | 65.0 / 70.4 / 84.0 |
| PIAA single config | 73.57 | 21.39 | 55.93 | 81.82 | 65.2 / 71.5 / 83.9 |
| MS frozen (mean over scales) | 76.92 | 23.57 | 61.54 | 83.54 | 70.6 / 74.5 / 85.6 |
| MS max over 14 views | 77.86 | 25.40 | 63.24 | 83.50 | 72.0 / 75.5 / 85.9 |

- Correlation between per-class gain and log relative area: **−0.43**.
- Largest gains: snowboard +20.8, book +15.4, knife +10.6, bottle +10.0, wine glass +10.0, mouse +8.3, cup +8.2.
- Losses: couch −3.8 and sandwich −2.2 (large objects).
- Classes from the paper's Table 6: mouse 44.6 → 52.9, spoon 36.5 → 42.2, cup 48.2 → 56.4.

### 2026-11-27 · Start
- Created the research plan.
- `scripts/ms_all.sh` running in the background: multi-scale extraction of the train splits.
