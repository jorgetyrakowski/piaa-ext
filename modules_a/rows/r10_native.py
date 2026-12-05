"""Row 10: DH-PVCL, native-aspect global view (tier S).

Full-frame view: short side 224, long side kept (~14x20 patches, interpolated position embeddings) instead of
the centre crop, which hides 9.3% of COCO positives. Hidden-positive AP 17.5 -> 30.6 with visible AP unchanged
(COCO hold-out). Delta vs B0: +0.63 / +0.91 / +2.09 / +0.20 at 0.78x (cheaper than B0).

Main table (VOC07 / VOC12 / COCO / NUS): 93.38 / 93.22 / 75.26 / 50.89; test compute 54.4 GFLOPs per image (0.78x B0).
Components: dh_pvcl + views 'native' + shared_cls.
"""
SPEC = dict(
    row="10",
    name="DH-PVCL, native-aspect global view (tier S)",
    encoder="fixed",
    cls="shared",
    heads=[(0.0, 2), (0.5, None)],
    weights="eq",
    combine="sum_max",
    final="closed",
    globals=["native"],
    expected=dict(map={'voc07': 93.38, 'voc12': 93.22, 'coco': 75.26, 'nus': 50.89}, gflops=54.4),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
