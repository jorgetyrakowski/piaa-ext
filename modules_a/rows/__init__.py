"""One module per main-table row (REPORT.md section 2). Each defines SPEC, a composition of the components in modules_a/:

  encoder     "original" (upstream batch-coupled SC-CLIP) | "fixed" (batch_fix.py)
  cls         "vanilla" (second CLIP encoder, upstream) | "shared" (shared_cls.py, rows 3-14)
  heads       [(alpha, cap), ...]   alpha: context_sub.py strength; cap: diversity_cap.py (None = upstream bank)
  weights     "eq" | "scene" (dh_pvcl.scene_weights)        combine: "max_sum" | "sum_max" (dh_pvcl.combine)
  final       PVCL final GDA fit: "upstream" (learn.param_estimation) | "closed" (same estimator, closed form)
  globals     global views (views.py), fused by max;  flip: add the mirrored centre view (fusion.unflip)
  tiles       (tile view, tile indices) | None;  tile_fusion: "max" | "mean";  local_cls: tile [CLS] (fusion.cls_branch)
  expected    the main-table result (test mAP, GFLOPs per image) this module reproduces
Run one row:  python -u -m modules_a.rows.r04_dh_pvcl --dataset coco      all rows: python -u -m modules_a.runner --dataset coco
"""
import importlib
import pkgutil

ROWS = {}
for _m in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
    _spec = importlib.import_module(f"{__name__}.{_m.name}").SPEC
    ROWS[_spec["row"]] = _spec
