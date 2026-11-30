"""Row 11: DH-PVCL, native-aspect + centre-crop views, max (tier 1).

Row 10 + the centre crop as a second global view (max over views; [CLS] mean of both).
Delta vs B0: +1.05 / +1.27 / +3.08 / +0.60 at 1.32x.

Main table (VOC07 / VOC12 / COCO / NUS): 93.80 / 93.58 / 76.25 / 51.29; test compute 92.1 GFLOPs per image (1.32x B0).
Components: row 10 + views 'centre' + fusion.fuse_views(max).
"""
SPEC = dict(
    row="11",
    name="DH-PVCL, native-aspect + centre-crop views, max (tier 1)",
    encoder="fixed",
    cls="shared",
    heads=[(0.0, 2), (0.5, None)],
    weights="eq",
    combine="sum_max",
    final="closed",
    globals=["native", "centre"],
    expected=dict(map={'voc07': 93.8, 'voc12': 93.58, 'coco': 76.25, 'nus': 51.29}, gflops=92.1),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
