# Third-party notices

`speedycell/_convnext.py` is derived from the official ConvNeXt implementation, pinned upstream reference `06f7b05f922e21914916406141f50f82b4a15852`, originally vendored by Patherea-P2P. The encoder computation is retained; registration decorators, timm dependency and unused factory/download functions are removed. Stochastic depth is fixed to identity, matching the verified checkpoints' zero drop-path setting. No P2P matching, FPN, training or detection heads are redistributed.

- Source: https://github.com/facebookresearch/ConvNeXt/blob/06f7b05f922e21914916406141f50f82b4a15852/models/convnext.py
- License: MIT, copyright Meta Platforms, Inc. and affiliates. Full text in `licenses/ConvNeXt-MIT.txt`. Original source attribution retained in the file header.
- Torchvision supplies ResNeXt as an installed dependency (BSD3-Clause): https://github.com/pytorch/vision/blob/main/LICENSE. Its implementation is not vendored here.

The U-Net decoder design follows DualU-Net; the final point heads, local classifier, portable inference/evaluation and editor are SpeedyCell software. No SAM, CellDETR, third-party segmentation training pipeline or private manuscript is bundled.

The software license does not grant rights to datasets, model weights, patient imagery, institutional marks or the manuscript. No standalone dataset examples or checkpoint binaries are bundled. `docs/figure1.png` reproduces the manuscript figure at the authors’ request; it is a paper illustration, not a dataset distribution or inference benchmark. The software MIT license does not override rights in its histology panels. Users must obtain each dataset from its original source and respect its terms. Public checkpoint distribution requires a separate rights review; registry URLs intentionally remain null.
