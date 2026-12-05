"""Row 6: DH-PVCL + 2 diagonal zoom tiles, max fusion.

Zoom: the image resized to 448 and centre-cropped, cut into 2x2 tiles of 224 encoded at SC-CLIP's native
scale (a 2x zoom); only the top-left and bottom-right tiles. Same banks (no new learning). Per tile max over
patches, max over tiles, then max with the global evidence. Delta vs B0: +0.55 / +0.72 / +3.02 / +0.55 at 1.53x.

Main table (VOC07 / VOC12 / COCO / NUS): 93.30 / 93.03 / 76.19 / 51.24; test compute 107.2 GFLOPs per image (1.53x B0).
Components: dh_pvcl (equal, sum_max) + views 'c_tiles' [0, 3] + fusion.fuse_views(max) + shared_cls.
"""
SPEC = dict(
    row="6",
    name="DH-PVCL + 2 diagonal zoom tiles, max fusion",
    encoder="fixed",
    cls="shared",
    heads=[(0.0, 2), (0.5, None)],
    weights="eq",
    combine="sum_max",
    final="closed",
    globals=["centre"],
    tiles=("c_tiles", [0, 3]),
    tile_fusion="max",
    expected=dict(map={'voc07': 93.3, 'voc12': 93.03, 'coco': 76.19, 'nus': 51.24}, gflops=107.2),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
