"""Row 13: DH-PVCL, squash view + 4 squash tiles + local [CLS] (tier L).

Full-frame (squash) global + 4 tiles, plus a local [CLS]: each tile's shared-trunk [CLS], averaged with the
global [CLS] ((global + mean tiles) / 2; a max loses 0.4-1.4). Delta vs B0: +1.62 / +1.99 / +5.43 / +1.22 at 2.69x.

Main table (VOC07 / VOC12 / COCO / NUS): 94.37 / 94.30 / 78.60 / 51.91; test compute 188.3 GFLOPs per image (2.69x B0).
Components: dh_pvcl + views 'squash', 'sq_tiles' + fusion.fuse_views(max) + fusion.cls_branch(local).
"""
SPEC = dict(
    row="13",
    name="DH-PVCL, squash view + 4 squash tiles + local [CLS] (tier L)",
    encoder="fixed",
    cls="shared",
    heads=[(0.0, 2), (0.5, None)],
    weights="eq",
    combine="sum_max",
    final="closed",
    globals=["squash"],
    tiles=("sq_tiles", [0, 1, 2, 3]),
    tile_fusion="max",
    local_cls=True,
    expected=dict(map={'voc07': 94.37, 'voc12': 94.3, 'coco': 78.6, 'nus': 51.91}, gflops=188.3),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
