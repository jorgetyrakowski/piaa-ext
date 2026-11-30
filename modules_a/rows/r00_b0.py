"""Row 0: B0 = original + SC-CLIP batch fix.

Row 0b with batch_fix.py: every image's features become independent of the other images in its batch.
The reference of every delta (paired-bootstrap CIs are vs this row).

Main table (VOC07 / VOC12 / COCO / NUS): 92.75 / 92.31 / 73.17 / 50.69; test compute 69.9 GFLOPs per image (1.00x B0).
Components: batch_fix.apply_batch_fix + row 0b.
"""
SPEC = dict(
    row="0",
    name="B0 = original + SC-CLIP batch fix",
    encoder="fixed",
    cls="vanilla",
    heads=[(0.0, None)],
    final="upstream",
    globals=["centre"],
    expected=dict(map={'voc07': 92.75, 'voc12': 92.31, 'coco': 73.17, 'nus': 50.69}, gflops=69.9),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
