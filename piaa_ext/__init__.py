"""piaa_ext: a training-free recipe for open-vocabulary multi-label recognition built on PIAA (ICML 2026).

Pipeline (see README.md and report/main.pdf):
  extract   single-scale SC-CLIP features and [CLS] embeddings of several encoders   (piaa_ext.extract)
  crops     one pass over 30 centre + 30 full-frame grid crops with every patch head  (piaa_ext.crops)
  evaluate  train-label selection of every choice; ladder / alone / leave-one-out     (piaa_ext.evaluate)

  python -m piaa_ext all --dataset voc07
"""
