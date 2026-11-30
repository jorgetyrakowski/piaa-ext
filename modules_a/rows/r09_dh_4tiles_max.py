"""Row 9: DH-PVCL + 4 zoom tiles, max fusion.

Row 8 with max fusion ('present anywhere'; picked on the COCO hold-out): +0.73 COCO over mean.
Delta vs B0: +1.16 / +1.31 / +4.60 / +0.70 at 2.53x.

Main table (VOC07 / VOC12 / COCO / NUS): 93.91 / 93.62 / 77.77 / 51.39; test compute 176.7 GFLOPs per image (2.53x B0).
Components: dh_pvcl + views 'c_tiles' + fusion.fuse_views(max).
"""
SPEC = dict(
    row="9",
    name="DH-PVCL + 4 zoom tiles, max fusion",
    encoder="fixed",
    cls="shared",
    heads=[(0.0, 2), (0.5, None)],
    weights="eq",
    combine="sum_max",
    final="closed",
    globals=["centre"],
    tiles=("c_tiles", [0, 1, 2, 3]),
    tile_fusion="max",
    expected=dict(map={'voc07': 93.91, 'voc12': 93.62, 'coco': 77.77, 'nus': 51.39}, gflops=176.7),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
