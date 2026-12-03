# SpeedyCell

**Companion software for _SpeedyCell: Efficient Point-Based Nucleus Detection and Classification with Instance-Level Uncertainty_.**

[**Launch app →**](http://127.0.0.1:8765) · [Run locally](#quickstart) · [Evaluation](docs/evaluation.md) · [Model cards](docs/models.md) · [Deployment](docs/deployment.md)

> The button opens your **local** server after `speedycell serve`. This release is designed for local execution. Six pretrained weights are available as public downloads. No prediction is simulated when weights are unavailable.

SpeedyCell predicts class-independent nucleus centres, foreground classes, presence confidence and a spatial Gaussian. A single U-Net decoder serves detection and local classification. Choose ResNeXt-50 32×4d or ConvNeXt-B. No instance segmentation or semantic branch is required.

## Method overview

![Figure 1 — SpeedyCell architecture](docs/figure1.png)

**Figure 1.** A shared encoder and a single U-Net decoder support class-independent detection and local classification. Intermediate and final decoder features are fused at stride4 to predict nucleus presence, centre offsets and a Gaussian covariance. The classifier samples full-resolution features at each retained centre and predicts its foreground class. These outputs provide separate measures of uncertainty in presence, class and centre location.

*Reproduced from the manuscript schematic. The displayed centres are GT-derived and the uncertainty panels are illustrative, not experimental predictions. Covariance describes centre dispersion, not nuclear boundaries. Localization uncertainty is the maximum directional standard deviation √(λmax(Σ)), consistent with the software.*

The repository provides the final ResNeXt-50 and ConvNeXt-B implementations, reproducible inference/evaluation tools, and a local review application. It contains no manuscript development history or discarded architecture variants.

<details>
<summary>Preview the local annotation workspace</summary>

![SpeedyCell review workspace](docs/studio-empty.png)

</details>

## Quickstart

Python 3.10–3.12 (3.10 and 3.12 validated); CPU works, CUDA is optional. FP32 is the verified reference mode. Create an isolated environment:

```bash
git clone https://github.com/davidanglada/SpeedyCell.git
cd SpeedyCell
python -m venv .venv
source .venv/bin/activate
# Linux CPU installation (on macOS, skip this line and use pip install -e .)
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
pip install -e .
speedycell models
```

Weights are hosted on [Google Drive](https://drive.google.com/drive/folders/16RylWz-T4vOcq-tCqVl9-z8s-osnkCcM). Download a registered model; the command verifies its SHA256:

```bash
speedycell download bcdata-resnext-v1 --cache weights
speedycell infer patch.png --model bcdata-resnext-v1 --weights weights/bcdata-resnext-v1.pt --output prediction.json
```

Create `local-weights.json` (paths relative to this file):

```json
{"bcdata-resnext-v1": "weights/bcdata-resnext-v1.pt"}
```

```bash
speedycell serve --weights-config local-weights.json
# Open http://127.0.0.1:8765
```

Without a weights configuration the editor still supports manual annotation and session import; model inference is explicitly unavailable. No random weights are used for inference.

## Review workflow

1. Drop one or more PNG/JPEG/WebP patches into the workspace.
2. Select a stain-compatible model and run inference.
3. Rank **5,10,15 or a custom number of nuclei** by presence, class or position uncertainty, independently.
4. Inspect context and original class probabilities. Move centres, change classes, remove false detections, add missed nuclei, and mark reviewed.
5. Undo/redo, save an image-containing session, or export CSV, point JSON or COCO keypoints.

Predictions are immutable records; annotations are separate editable records. Manual nuclei never acquire model probabilities. A high score marks a review candidate, **not a known error or missing annotation**. See [application guide](docs/app.md).

## Three uncertainty measures

| Task | Score | Interpretation |
|---|---|---|
| Presence | `1 − p` | Complement of correspondence confidence |
| Class | `−Σ q log(q) / log(C)` | Entropy over foreground classes |
| Position | `sqrt(lambda_max(Sigma))` | Maximum directional standard deviation, in original image pixels |

All interfaces use `speedycell/uncertainty.py`. Covariance is converted from grid units to pixel² by multiplying by16. Ellipses show centre covariance, not nuclear contours or calibrated confidence regions. There is no combined uncertainty score.

## Models and architecture

Six registered checkpoint configurations: BCData, PanNuke and Patherea Breast P1, each with both encoders. Class orders and checkpoint hashes are explicit. The registry does not assume all Ki67 datasets share classes. [Architecture and coordinate conventions](docs/architecture.md).

The local classifier samples16 final decoder features at the floating predicted centre, duplicates the vector to32, and applies the checkpoint-compatible MLP. Detection fuses stride4 intermediate64 and pooled final16 features into32 channels. The two state-dict naming layouts describe identical computations, not additional branches.

## Train and evaluate

```bash
speedycell evaluate evaluation.json --model pannuke-resnext-v1 --output evaluation-results --class-metric pannuke_weighted
speedycell train training.json
```

[Training manifest and recipe](docs/training.md) · [Evaluation schemas, populations and matching](docs/evaluation.md).

The portable training entry point preserves the final losses and target convention, but is not claimed to reproduce historical runs bit-for-bit. Dataset adapters must supply the original points, classes, splits and ignored supervision explicitly; no annotations are synthesized. Full checkpoints and datasets remain external.

## Tests

```bash
pip install -e '.[test]'
pytest
```

The release validation record distinguishes controlled unit tests from real checkpoint parity and browser inference. No private images, credentials, manuscript files or model binaries are included. See [validation](docs/validation.md), [third-party notices](THIRD_PARTY_NOTICES.md) and [release status](docs/release.md).

## Citation and use

Use `CITATION.cff` for the software. The manuscript is titled **SpeedyCell: Efficient Point-Based Nucleus Detection and Classification with Instance-Level Uncertainty**; no publication DOI or acceptance is claimed here. Research software, not a diagnostic device.
