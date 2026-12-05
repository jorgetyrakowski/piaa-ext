"""Row 0b: Original PIAA code (reproduction).

Upstream PIAA, unchanged: batch-coupled SC-CLIP patches, upstream PVCL bank (512 lowest-entropy patches per class,
Stage II, GDA), vanilla CLIP [CLS] from a second encoder, PAA fusion. Reproduces the paper (92.5 / 92.2 / 73.2 / 50.6).
The encoder runs with batch size 128 in label-file order, like learn.py / test.py (its output depends on the batch).

Main table (VOC07 / VOC12 / COCO / NUS): 92.49 / 92.16 / 73.16 / 50.61; test compute 69.9 GFLOPs per image (1.00x B0).
Components: encoders.load_scclip(fixed=False), encoders.load_clip, pvcl.fit_head (cap None), fusion.paa.
"""
SPEC = dict(
    row="0b",
    name="Original PIAA code (reproduction)",
    encoder="original",
    cls="vanilla",
    heads=[(0.0, None)],
    final="upstream",
    globals=["centre"],
    expected=dict(map={'voc07': 92.49, 'voc12': 92.16, 'coco': 73.16, 'nus': 50.61}, gflops=69.9),
)

if __name__ == "__main__":
    from modules_a.runner import main
    main(default_rows=[SPEC["row"]])
