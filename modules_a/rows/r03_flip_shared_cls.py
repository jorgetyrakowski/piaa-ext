"""Row 3: B0 + flip view, shared-trunk [CLS].

The vanilla CLIP pass is replaced by shared_cls.py ([CLS] from SC-CLIP's own trunk, bit-identical), which pays
for a second SC-CLIP pass on the horizontally flipped image. Flip patch maps are mirrored back and averaged
with the centre maps before the max over patches; [CLS] probabilities are averaged over both views.
Delta vs B0: +0.09 / +0.07 / +0.18 / +0.29 at 1.08x compute (shared_cls alone: 0.54x, identical mAP).

Main table (VOC07 / VOC12 / COCO / NUS): 92.84 / 92.38 / 73.35 / 50.98; test compute 75.3 GFLOPs per image (1.08x B0).
Components: shared_cls + views 'flip' + fusion.unflip on top of row 0.
"""
SPEC = dict(
    row="3",
    name="B0 + flip view, shared-trunk [CLS]",
    encoder="fixed",
    cls="shared",
    heads=[(0.0, None)],
    final="upstream",
    globals=["centre"],
    flip=True,
    expected=dict(map={'voc07': 92.84, 'voc12': 92.38, 'coco': 73.35, 'nus': 50.98}, gflops=75.3),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
