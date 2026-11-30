"""Row 4: DH-PVCL: [raw, cap 2] + [context-subtracted], shared-trunk [CLS].

Two PVCL heads on the same tokens (dh_pvcl.py): raw features with a cap-2 bank (row 1's idea) and context-
subtracted features with the upstream bank (row 2's idea), late-fused per class with label-free scene-ness
weights (equal weights: within +-0.03). One encoder pass + one block: 0.54x B0 compute.
Delta vs B0: +0.46 / +0.39 / +1.40 / +0.39 (the NUS loss of row 2 disappears).

Main table (VOC07 / VOC12 / COCO / NUS): 93.21 / 92.70 / 74.57 / 51.08; test compute 37.7 GFLOPs per image (0.54x B0).
Components: dh_pvcl (diversity_cap cap=2 + context_sub alpha=0.5, scene weights, max_sum) + shared_cls.
"""
SPEC = dict(
    row="4",
    name="DH-PVCL: [raw, cap 2] + [context-subtracted], shared-trunk [CLS]",
    encoder="fixed",
    cls="shared",
    heads=[(0.0, 2), (0.5, None)],
    weights="scene",
    combine="max_sum",
    final="upstream",
    globals=["centre"],
    expected=dict(map={'voc07': 93.21, 'voc12': 92.7, 'coco': 74.57, 'nus': 51.08}, gflops=37.7),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
