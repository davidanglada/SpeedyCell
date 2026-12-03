# Models and weights

`speedycell/registry.json` is the authoritative model registry. Six models are currently verified against real checkpoints. All inference is FP32 by default, both encoders use ImageNet pretraining, and model weights must not be interpreted as diagnostic certification.

| Dataset | Stain | Foreground class IDs/order | Native size | Threshold | NMS | Match |
|---|---|---|---:|---:|---:|---:|
| BCData | Ki67 IHC |1positive,2negative|640|0.5|8|12|
| PanNuke | H&E |1neoplastic,2inflammatory,3connective,4necrotic,5epithelial|256|0.5|8|12|
| Patherea Breast P1 | Ki67 IHC |1tumor+,2tumor−,4other+,5other−|224|0.5|8|16|

These are explicit operational defaults for this release, not universally optimal thresholds. No new threshold was selected on test for the software release. Physical mpp is unknown in the registry; do not infer physical equivalence from magnification labels. Other Ki67 models are not silently substituted. Model cards apply only to the listed stains/classes; new domains need evaluation.

Each entry contains a public Google Drive `url`, the downloadable file's `sha256`, and `source_sha256` for the audited training checkpoint. All six downloads have been verified without authentication. `speedycell download MODEL --cache weights` checks integrity and caches atomically; unexpected HTML or altered files fail checksum verification. The [public folder](https://drive.google.com/drive/folders/16RylWz-T4vOcq-tCqVl9-z8s-osnkCcM) also contains the release manifest.

Local inference checks the checkpoint hash before loading. Exact audited legacy files are accepted with their existing state-dict names. Legacy files may contain optimizer metadata; only an exact registered source hash enables their trusted pickle loader. New public checkpoints should contain only `{"state_dict": model.state_dict(), "format":"speedycell-state-dict-v1"}` and load with `weights_only=True`. Do not register an untrusted pickle. When changing a registry entry, verify class ordering, head layout, architecture and output parity again.

To distribute a weights-only file, use `speedycell convert-weights --model MODEL --input audited.pt --output public.pt`. The command accepts only an audited source checksum and prints the new checksum to insert in `sha256`. Weights remain outside git. Trained custom models require a new explicit registry entry and checksum; never override a published ID with different weights.

## Public downloads

| Model | Weights |
|---|---|
| `bcdata-resnext-v1` | [Download](https://drive.usercontent.google.com/download?id=1HVshWZyAqCdp3vWrZ8kBGYoYo_16awa0&export=download&confirm=t) |
| `bcdata-convnext-v1` | [Download](https://drive.usercontent.google.com/download?id=1Mo6dHfVLjrc7khh_8qRNKEx1dHnAkJdD&export=download&confirm=t) |
| `pannuke-resnext-v1` | [Download](https://drive.usercontent.google.com/download?id=1ZRmprcKy5z1dtDPk_8kiGB80LNXdTQDQ&export=download&confirm=t) |
| `pannuke-convnext-v1` | [Download](https://drive.usercontent.google.com/download?id=1KBNaL6UgmEpI2HEkKKMIAbti2virluvg&export=download&confirm=t) |
| `patherea-resnext-v1` | [Download](https://drive.usercontent.google.com/download?id=1a2obEFHdwOstrUGfGWYPmSz6GzU0lTWZ&export=download&confirm=t) |
| `patherea-convnext-v1` | [Download](https://drive.usercontent.google.com/download?id=1hgzwIwGwPwOSgQC_tvyBv8ANb2407gKp&export=download&confirm=t) |

SHA256 and exact source provenance: [public-weights.json](public-weights.json).
