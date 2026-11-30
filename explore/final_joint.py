"""Joint single configuration for the final multi-scale pipeline, chosen on the pooled TRAIN splits.
Grids are cached in results/grids/<ds>_<split>.json so datasets can be added incrementally.

  python -m explore.final_joint voc07 voc12 coco [nus]
"""
import json
import os
import sys

import numpy as np

from explore.final_eval import grid, summaries

GD = "results/grids"


def get_grid(ds, split, grids="1234"):
    p = os.path.join(GD, f"{ds}_{split}_g{grids}.json")
    if os.path.exists(p):
        return {tuple(json.loads(k)): v for k, v in json.load(open(p)).items()}
    R = grid(*summaries(ds, split, grids))
    os.makedirs(GD, exist_ok=True)
    json.dump({json.dumps(list(k)): v for k, v in R.items()}, open(p, "w"))
    return R


def main(dss):
    G = {ds: {s: get_grid(ds, s) for s in ("train", "test")} for ds in dss}
    keys = set.intersection(*[set(G[d]["train"]) for d in dss])
    best = {d: max(G[d]["train"].values()) for d in dss}
    regret = {k: np.mean([G[d]["train"][k] - best[d] for d in dss]) for k in keys}
    joint = max(regret, key=regret.get)
    print("JOINT (pooled train) cfg:", joint, f"mean train regret {regret[joint]:.2f}")
    out = {}
    for d in dss:
        own = max(G[d]["train"], key=G[d]["train"].get)
        out[d] = dict(joint=G[d]["test"][joint], own=G[d]["test"][own], own_cfg=list(own))
        print(f"{d:6s} joint test={G[d]['test'][joint]:6.2f}  own-train test={G[d]['test'][own]:6.2f}  own={own}")
    json.dump(dict(joint=list(joint), rows=out), open("results/final_joint.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
