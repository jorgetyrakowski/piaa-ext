"""Row 1: B0 + diversity-capped bank (<= 4 / image).

Stage I keeps the entropy ranking but at most 4 bank patches per source image (bank from ~28 instead of ~11
images per class). Delta vs B0: -0.07 / -0.01 / +0.85 / +0.37.

Main table (VOC07 / VOC12 / COCO / NUS): 92.68 / 92.30 / 74.02 / 51.06; test compute 69.9 GFLOPs per image (1.00x B0).
Components: diversity_cap.select(cap=4) on top of row 0.
"""
SPEC = dict(
    row="1",
    name="B0 + diversity-capped bank (<= 4 / image)",
    encoder="fixed",
    cls="vanilla",
    heads=[(0.0, 4)],
    final="upstream",
    globals=["centre"],
    expected=dict(map={'voc07': 92.68, 'voc12': 92.3, 'coco': 74.02, 'nus': 51.06}, gflops=69.9),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
