import sys, time
from piaa_ext.summ import summaries
for ds in sys.argv[1:]:
    for sp in ("train", "test"):
        t0 = time.time(); s = summaries(ds, sp); print(ds, sp, s["pmax"].shape, f"{time.time()-t0:.0f}s", flush=True)
