# Point-supervised training

The portable trainer provides final-architecture training and resume, without dataset-private dependencies. It is not a bitwise recreation of every historical campaign. Freeze your manifests and initialization, and record the precise recipe before comparing results. Physical batch1 and gradient accumulation bound memory. CPU works for tests; practical training requires a GPU.

Training manifest paths are relative to the training configuration directory:

```json
{"train":[{"image":"data/train.png","points":[[20,30],[50,60]],"classes":[1,2]}],"validation":[{"image":"data/val.png","points":[[22,33]],"classes":[1]}]}
```

Configuration example:

```json
{"model":"bcdata-resnext-v1","manifest":"train-manifest.json","output":"run-001","encoder_weights":"weights/imagenet-resnext.pt","seed":17,"epochs":100,"effective_batch":16,"lr":0.0001,"weight_decay":0.002,"augment":true,"device":"cuda"}
```

Initialize encoder from your explicitly supplied ImageNet weights; if omitted, initialization is random and must be reported as such. `class_weights` may be an explicit list in registry order; omission means unweighted CE. No weights are estimated using validation/test. Augmentation:horizontal/vertical flips and90-degree rotations applied to both pixels and points. No resize. Preserve official patient splits and exclusion rules. Images must match registry native size. Unknown-class/ignored annotations require an explicit adapter before training; they must not be relabeled as negatives silently.

Heads start with correspondence bias−5, zero mean-offset projection, and identity covariance in cell². Checkpoint loading replaces this initialization completely. Targets:local3×3 compatible assignments at stride4, bounded offsets, ambiguous ties ignored, coverage-preserving assignment fallback. Positive candidate weights sum to1 per GT nucleus. Correspondence loss is BCE normalized by number of positive candidates. Localization loss is4×SmoothL1 plus Gaussian NLL with10-epoch ramp. Classification CE samples the predicted floating locations with offsets detached, weighted by per-GT responsibility. No semantic loss, evidential model or BSCE-GRA variant is included.

AdamW, cosine over the configured budget, no warmup. Optional `gradient_clip` is explicit. Checkpoints:last.pt,strictly best validation macro-F1 at the registry threshold,best.pt,and final.pt. Earliest checkpoint wins a tie. With no validation only last/final are saved. Test is never selected on. Resume by setting `resume` to the prior last.pt and keeping the same total optimization budget. RNG,optimizer,scheduler and histories are retained. The output directory must be new unless resuming.
