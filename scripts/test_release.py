import numpy as np, os, tempfile
from piaa_ext.extract import _release
p = os.path.join(tempfile.mkdtemp(), "t.npy")
a = np.lib.format.open_memmap(p, mode="w+", dtype=np.float16, shape=(1000, 196, 512))
a[:500] = 1.0; _release(a); a[500:] = 2.0; _release(a); a.flush(); del a
b = np.load(p, mmap_mode="r"); print("check", float(b[:500].mean()), float(b[500:].mean())); os.remove(p)
