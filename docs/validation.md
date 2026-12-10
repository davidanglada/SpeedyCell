# Release validation — 2026-12-03

Tests were executed on Linux CPU. They validate software behavior, not a new scientific performance campaign.

## Real checkpoint parity

One actual image per dataset was evaluated with both encoders: six checkpoint/image combinations. Original and extracted model tensors (correspondence, offsets, Cholesky factors, covariance, final classifier features) had maximum absolute difference **0**. Postprocessed centres, class probabilities and pixel covariances also matched (tolerances 1e-6 for centres/probabilities, 1e-5 for covariances). Threshold was explicitly0.5 and suppression radius8px for this check.

| Dataset | ResNeXt detections | ConvNeXt detections |
|---|---:|---:|
| BCData |141|137|
| PanNuke |16|13|
| Patherea Breast P1 |15|15|

These counts identify parity fixtures; they are not dataset performance estimates. A newly created isolated Python3.10 environment with pinned CPU torch2.7.1/torchvision0.22.1 and the package dependencies reproduced all six outputs. No shared research environment was changed.

## Automated checks

Eleven tests passed: shared uncertainty formulas/units/zero probabilities, covariance transforms, constrained one-to-one matching (duplicates, omissions and radius boundary), stable NMS, ECE/ACE edge cases, grid-coordinate round trip, finite training loss and gradients, save/reload parity, morphology conventions, evaluator error populations, native tiling/padding, interruption/resume through an optimizer update, and rejection of imported scores inconsistent with the shared formulas. Several checks are grouped into a single test.

Real-browser checks passed with BCData ResNeXt, PanNuke ConvNeXt and Patherea ConvNeXt:

- Actual checkpoint inference, not simulated predictions.
- Three independent review orderings, exact top5/10/15 and custom counts, and uncertainty thresholds.
- Moving centres, adding/deleting nuclei, adding/changing classes, review status, undo/redo.
- Immutable original outputs and absent probabilities for manually added nuclei.
- Session round trip with unchanged coordinates/classes; point/COCO export counts.
- Malformed-session rejection and responsive tablet layout.

Browser automation bypasses CSP in its test context solely to evaluate its introspection helpers. An additional real inference test passed in a separate browser context with CSP enforced. Product pages retain their restrictive CSP. API checks separately verified CSRF rejection, unknown model/job errors and cancellation of a real inference job. The included browser runner requires your own licensed test image, local weights and running server; data/weights are deliberately not bundled.

The evaluator was also exercised on real Patherea and PanNuke images. TP/FP/FN matched the original constrained evaluator exactly; PanNuke included real GT instance masks and morphology output. These small fixtures verify plumbing, not full-dataset performance.

A text-only Claude review identified session validation and provenance issues; fixes were followed by browser regression tests. Original prediction arrays are now frozen, imported scores are checked by the shared Python implementation, and corrected-point exports use an explicit field allow-list.

## Scope and limitations

Real-image parity currently covers one image per dataset per encoder, not every pixel of every dataset. GPU, Windows and Docker execution have not been independently tested in this release. No claims of universal latency, memory use or equivalent full-image versus tiled inference are made. No fresh full training campaign was run; the portable trainer is a documented implementation with smoke-tested resume, not a bitwise historical replay. Ignored supervision requires a dataset adapter and is rejected rather than silently relabeled.

The public application screenshot shows the real empty editor. The README architecture figure now includes real predictions from the public PanNuke ResNeXt checkpoint, matching the manuscript’s A/B examples; the recorded probabilities and covariance reproduce all three displayed uncertainties. The application does not require ground truth for review prioritization.

## Public-download installation check — 2026-12-03

A fresh anonymous clone and isolated Python 3.12 environment on macOS ARM64 installed successfully. All six published Drive files downloaded without authentication through `speedycell download` and matched their registered SHA256 hashes. Their state tensors were verified identical to the audited source files before publication.

The local browser studio ran BCData ResNeXt using only the public downloaded weights and produced 126 nuclei on a real 640×640 BCData patch. Presence/class/position ranking and top-5/10/15 controls were exercised. An annotation was changed from class 2 to class 1, moved from (417.225, 372.607) to (420, 375), and marked reviewed. The exported point JSON contained all 126 points, the corrected values and the public model hash.

JSON was retrieved through the explicit Copy JSON export control. The automation browser cannot retrieve blob downloads; direct file-download completion was therefore not independently verified in this run. The ordinary Point JSON/CSV/COCO download controls remain available, with an explicit retry link. This check used normal UI controls with CSP enforced. The hosted online inference service remains outside this local release.

The current nine-test core suite passed on this clean macOS environment; JavaScript syntax validation also passed. All six downloaded models loaded with strict state-dict matching. The three uncertainty formulas were independently recomputed for all 126 predictions and matched exactly.


## Repository refresh — 10 December 2026

The manuscript title and architecture figure were synchronized with the approved revision. Figure A/B values were checked against the public checkpoint's recorded probabilities and pixel-space covariance; `figure1-examples.json` records the model hash and outputs without private filesystem paths. The old editable schematic was removed because it no longer matched the current figure.

On the current source checkout, Python 3.12 passed all 11 tests (dependency deprecation warnings only). All six cached public weight files matched their registry SHA256 hashes. A fresh CPU inference on the BCData validation image returned 126 nuclei, each with detection, classification and localization uncertainty. This refresh reused the previously downloaded public weights; it did not repeat the browser editing/export test or download all weights again.
