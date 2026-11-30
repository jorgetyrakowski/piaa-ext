"""Row 7: DH-PVCL + flip + 2 diagonal zoom tiles, max fusion.

Row 6 + flip on the global view. Delta vs B0: +0.59 / +0.76 / +3.13 / +0.81 at 2.07x (the flip adds little on top of tiles).

Main table (VOC07 / VOC12 / COCO / NUS): 93.34 / 93.07 / 76.30 / 51.50; test compute 144.9 GFLOPs per image (2.07x B0).
Components: row 6 + views 'flip'.
"""
SPEC = dict(
    row="7",
    name="DH-PVCL + flip + 2 diagonal zoom tiles, max fusion",
    encoder="fixed",
    cls="shared",
    heads=[(0.0, 2), (0.5, None)],
    weights="eq",
    combine="sum_max",
    final="closed",
    globals=["centre"],
    flip=True,
    tiles=("c_tiles", [0, 3]),
    tile_fusion="max",
    expected=dict(map={'voc07': 93.34, 'voc12': 93.07, 'coco': 76.3, 'nus': 51.5}, gflops=144.9),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
