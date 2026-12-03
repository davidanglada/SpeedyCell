# Models and weights

`speedycell/registry.json` is the authoritative model registry. Six models are currently verified against real checkpoints. All inference is FP32 by default, both encoders use ImageNet pretraining, and model weights must not be interpreted as diagnostic certification.

| Dataset | Stain | Foreground class IDs/order | Native size | Threshold | NMS | Match |
|---|---|---|---:|---:|---:|---:|
| BCData | Ki67 IHC |1positive,2negative|640|0.5|8|12|
| PanNuke | H&E |1neoplastic,2inflammatory,3connective,4necrotic,5epithelial|256|0.5|8|12|
| Patherea Breast P1 | Ki67 IHC |1tumor+,2tumor−,4other+,5other−|224|0.5|8|16|

These are explicit operational defaults for this release, not universally optimal thresholds. No new threshold was selected on test for the software release. Physical mpp is unknown in the registry; do not infer physical equivalence from magnification labels. Other Ki67 models are not silently substituted. Model cards apply only to the listed stains/classes; new domains need evaluation.

Each entry contains `url:null`, `sha256:null` for future public files, and `source_sha256` for the exact audited existing checkpoint. Future Drive links must be direct HTTPS downloads accessible without the authors' credentials. After verifying redistribution rights, set URL and SHA256 of the actual downloadable file. `speedycell download MODEL` verifies integrity and caches atomically; Drive consent/login HTML is rejected by checksum. No private link is bundled.

Local inference checks the checkpoint hash before loading. Exact audited legacy files are accepted with their existing state-dict names. Legacy files may contain optimizer metadata; only an exact registered source hash enables their trusted pickle loader. New public checkpoints should contain only `{"state_dict": model.state_dict(), "format":"speedycell-state-dict-v1"}` and load with `weights_only=True`. Do not register an untrusted pickle. When changing a registry entry, verify class ordering, head layout, architecture and output parity again.

To distribute a weights-only file, use `speedycell convert-weights --model MODEL --input audited.pt --output public.pt`. The command accepts only an audited source checksum and prints the new checksum to insert in `sha256`. Weights remain outside git. Trained custom models require a new explicit registry entry and checksum; never override a published ID with different weights.
