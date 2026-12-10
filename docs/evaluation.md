# Reproducible evaluation

Predictions are the real JSON output of `speedycell infer`, after the recorded threshold and NMS. Evaluation does not silently rethreshold or rerun inference. Use separate output directories and identify fold/seed in the manifest. Example `evaluation.json`:

```json
{"fold":0,"seed":17,"images":[{"id":"patch-001","prediction":"predictions/patch-001.json","ground_truth":"gt/patch-001.json"}]}
```

GT JSON: `{"points":[[10.5,20.0],[40,50]],"classes":[1,2]}`. Class IDs must follow the selected model registry. Paths are relative to the manifest. Optional `instance_masks` points to an `N×H×W` boolean NumPy array in exactly GT point order. Do not infer masks from point-only annotations.

```bash
speedycell evaluate evaluation.json --model bcdata-resnext-v1 --output results
speedycell evaluate evaluation.json --model pannuke-resnext-v1 --output results-weighted --class-metric pannuke_weighted
```

Matching maximizes the number of admissible one-to-one pairs at the configured radius, then minimizes distance. Radius is in original image pixels. Patherea integer conversion applies to predicted coordinates for matching only; GT coordinates are used as supplied. No sentinels, invented nuclei or recovery of FN. Detection error is a retained unmatched prediction. Classification error is wrong foreground class among matched predictions. Localization error is floating centre residual strictly>6 or>8px. `--cohort correct_class` restricts localization to matched, correctly classified nuclei; default is all matched. False negatives have no prediction uncertainty.

Standard class F1 uses the global class-independent matches above and includes class confusion, unmatched predictions and unmatched GT. It does not implement the separate classwise matching used for BCData/LNET/GNET performance in the manuscript. `pannuke_weighted` gives matched class-confusion FP/FN weight2, unmatched FP/FN weight1, following the previously audited CellDETR/PanNuke formula. The selected formula is recorded. No metrics from different protocols are merged.

ECE:15 equal-width confidence bins. ACE:15 quantile bins with duplicate edges collapsed, consistent with the audited adaptive implementation; no chance-level confidence rescaling. Detection calibration uses p versus matched status. Classification uses maximum foreground probability versus correctness, conditional on matching. AUROC:1−p for detection errors, normalized entropy for class errors; localization AUROC and KS use sqrt(lambda_max(Sigma_pixel2)). Empty or single-outcome populations return null. These operational cohorts are threshold dependent and do not assess raw candidate calibration. No probability temperature fitting.

Outputs:results.json,per_prediction.csv,per_image.csv,reliability diagrams and eCDF PNG/PDF. Morphology, when supplied, uses area, Crofton perimeter with4 directions,circularity4πA/P²,solidity,and elongation sqrt(max/min covariance eigenvalue). Masks<5pixels or degenerate masks are invalid. Adjusted descriptive rank correlations use log area and categorical GT class, excluding truncated masks and centres within20px of an image edge. No iid-nucleus significance or clinical utility is inferred. The CLI reports per-manifest metrics. Reproducing manuscript tables additionally requires their checkpoint populations, fold/seed aggregation and task-specific matching settings; the six downloadable models are inference checkpoints, not the complete set of experimental replicates.

No patient-clustered inference is invented when patient identifiers are absent. Statistical confidence intervals across patients/folds remain a separate analysis using exported records. Localization discrimination is not calibrated spatial coverage.

The portable evaluator does not currently aggregate the paper’s conditional-retrieval, inter-annotator disagreement or case-level Ki67 analyses. Its exported prediction records provide inputs for those analyses; do not interpret a single CLI run as reproducing every manuscript table.
