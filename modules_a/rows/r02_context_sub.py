"""Row 2: B0 + context subtraction alpha = 0.5 (teammate 1's T1).

x - 0.5 * image-mean patch, in the bank and at test time (single head). Delta vs B0: +0.02 / +0.19 / +0.88 / -0.29
(helps objects, hurts NUS scene labels). Re-implemented only to check how it stacks (row 4).

Main table (VOC07 / VOC12 / COCO / NUS): 92.77 / 92.50 / 74.05 / 50.40; test compute 69.9 GFLOPs per image (1.00x B0).
Components: context_sub.ctx_sub(alpha=0.5) on top of row 0.
"""
SPEC = dict(
    row="2",
    name="B0 + context subtraction alpha = 0.5 (teammate 1's T1)",
    encoder="fixed",
    cls="vanilla",
    heads=[(0.5, None)],
    final="upstream",
    globals=["centre"],
    expected=dict(map={'voc07': 92.77, 'voc12': 92.5, 'coco': 74.05, 'nus': 50.4}, gflops=69.9),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
