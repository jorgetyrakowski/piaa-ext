"""Row 8: DH-PVCL + 4 zoom tiles, mean fusion.

All 4 centre tiles, fused with the global evidence by the mean (teammate 1's 5-view rule: their COCO 76.84).
Delta vs B0: +1.12 / +1.16 / +3.87 / +1.04 at 2.53x. Best on NUS (scene labels) among rows 6-9.

Main table (VOC07 / VOC12 / COCO / NUS): 93.87 / 93.47 / 77.04 / 51.73; test compute 176.7 GFLOPs per image (2.53x B0).
Components: dh_pvcl + views 'c_tiles' + fusion.fuse_views(mean).
"""
SPEC = dict(
    row="8",
    name="DH-PVCL + 4 zoom tiles, mean fusion",
    encoder="fixed",
    cls="shared",
    heads=[(0.0, 2), (0.5, None)],
    weights="eq",
    combine="sum_max",
    final="closed",
    globals=["centre"],
    tiles=("c_tiles", [0, 1, 2, 3]),
    tile_fusion="mean",
    expected=dict(map={'voc07': 93.87, 'voc12': 93.47, 'coco': 77.04, 'nus': 51.73}, gflops=176.7),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
