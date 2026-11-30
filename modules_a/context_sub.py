"""Row 2 component (teammate 1's T1 idea, re-checked here): context subtraction on raw patch tokens.

x_i <- x_i - alpha * mean_j x_j (image-mean patch), applied in the PVCL bank AND at test time, before L2
normalisation. Removes the context shared by all patches (e.g. "handbag" firing wherever a person is).
alpha = 0.5 alone: +0.02 / +0.19 / +0.88 / -0.29 (VOC07 / VOC12 / COCO / NUS): helps objects, hurts scene labels.
Used as the second head of DH-PVCL (dh_pvcl.py), where the NUS loss disappears.
"""


def ctx_sub(f, alpha):
    """[B,N,D] raw tokens -> x - alpha * image-mean patch; alpha = 0 is a no-op."""
    if not alpha:
        return f
    x = f.float()
    return (x - alpha * x.mean(1, keepdim=True)).to(f.dtype)
