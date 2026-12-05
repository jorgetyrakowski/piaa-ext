"""Command line: python -m piaa_ext {extract,crops,evaluate,all} --dataset voc07 [voc12 coco nus]

  extract   single-scale SC-CLIP features, B/16 [CLS], CLIP-L/14 / EVA02-L/14 / SigLIP2 embeddings, text embeddings
  crops     the 60-crop pass with every patch head ($PIAA_CACHE/msf_final)
  evaluate  train-label selection, ladder / alone / leave-one-out -> results/final_report.json
  all       the three in order
"""
import argparse

from .config import DATASETS


def main():
    ap = argparse.ArgumentParser(prog="python -m piaa_ext", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "crops", "evaluate", "all"])
    ap.add_argument("--dataset", nargs="+", required=True, choices=DATASETS)
    ap.add_argument("--out", help="result file (default results/final_report.json)")
    a = ap.parse_args()
    for ds in a.dataset:
        if a.stage in ("extract", "all"):
            from .extract import global_embeddings, single_scale
            single_scale(ds)
            global_embeddings(ds)
        if a.stage in ("crops", "all"):
            from .crops import crop_pass
            crop_pass(ds)
    if a.stage in ("evaluate", "all"):
        from .evaluate import evaluate
        evaluate(a.dataset, a.out)


if __name__ == "__main__":
    main()
