"""Row 12: DH-PVCL, centre + squash views, 2 diagonal squash tiles (tier M).

Squash = the whole frame resized to a square (224 global, 448 -> 2x2 tiles): full coverage at no extra cost,
but aspect distortion costs ~1.3-1.6 AP on visible objects; pairing with the centre view undoes it.
Delta vs B0: +1.24 / +1.45 / +4.16 / +0.91 at 2.07x (row 7 at the same cost: +1.32 avg; this: +1.94).

Main table (VOC07 / VOC12 / COCO / NUS): 93.99 / 93.76 / 77.33 / 51.60; test compute 144.9 GFLOPs per image (2.07x B0).
Components: dh_pvcl + views 'centre', 'squash', 'sq_tiles' [0, 3] + fusion.fuse_views(max).
"""
SPEC = dict(
    row="12",
    name="DH-PVCL, centre + squash views, 2 diagonal squash tiles (tier M)",
    encoder="fixed",
    cls="shared",
    heads=[(0.0, 2), (0.5, None)],
    weights="eq",
    combine="sum_max",
    final="closed",
    globals=["centre", "squash"],
    tiles=("sq_tiles", [0, 3]),
    tile_fusion="max",
    expected=dict(map={'voc07': 93.99, 'voc12': 93.76, 'coco': 77.33, 'nus': 51.6}, gflops=144.9),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
