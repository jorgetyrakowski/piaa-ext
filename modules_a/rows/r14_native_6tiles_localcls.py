"""Row 14: DH-PVCL, native view + 6 native tiles + local [CLS] (tier XL).

Native-aspect global + 2x3 native tiles (short side 448, overlapping along the long side) + local [CLS]: full
coverage without distortion (hidden-positive AP 38.7, visible 79.3 on the COCO hold-out). Best overall:
+2.07 / +2.32 / +6.77 / +1.42 vs B0 at 4.01x.

Main table (VOC07 / VOC12 / COCO / NUS): 94.82 / 94.63 / 79.94 / 52.11; test compute 280.4 GFLOPs per image (4.01x B0).
Components: dh_pvcl + views 'native', 'nat_tiles' + fusion.fuse_views(max) + fusion.cls_branch(local).
"""
SPEC = dict(
    row="14",
    name="DH-PVCL, native view + 6 native tiles + local [CLS] (tier XL)",
    encoder="fixed",
    cls="shared",
    heads=[(0.0, 2), (0.5, None)],
    weights="eq",
    combine="sum_max",
    final="closed",
    globals=["native"],
    tiles=("nat_tiles", [0, 1, 2, 3, 4, 5]),
    tile_fusion="max",
    local_cls=True,
    expected=dict(map={'voc07': 94.82, 'voc12': 94.63, 'coco': 79.94, 'nus': 52.11}, gflops=280.4),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
