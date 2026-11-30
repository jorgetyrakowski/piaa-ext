"""Row 5: DH-PVCL + flip.

Row 4 + row 3's flip view (per head, flip maps mirrored back and averaged before the max). Additive:
+0.60 / +0.46 / +1.60 / +0.70 vs B0 at 1.08x.

Main table (VOC07 / VOC12 / COCO / NUS): 93.35 / 92.77 / 74.77 / 51.39; test compute 75.3 GFLOPs per image (1.08x B0).
Components: row 4 + views 'flip' + fusion.unflip.
"""
SPEC = dict(
    row="5",
    name="DH-PVCL + flip",
    encoder="fixed",
    cls="shared",
    heads=[(0.0, 2), (0.5, None)],
    weights="scene",
    combine="max_sum",
    final="upstream",
    globals=["centre"],
    flip=True,
    expected=dict(map={'voc07': 93.35, 'voc12': 92.77, 'coco': 74.77, 'nus': 51.39}, gflops=75.3),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
