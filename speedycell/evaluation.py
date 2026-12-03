"""Explicit point-matching, calibration and conditional error populations."""

import json, csv
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp, spearmanr
from sklearn.metrics import roc_auc_score
from .uncertainty import scores
from .registry import registry


def match(points, gt, radius):
    p = np.asarray(points, float).reshape(-1, 2)
    g = np.asarray(gt, float).reshape(-1, 2)
    if radius <= 0:
        raise ValueError("Matching radius must be positive")
    if not np.isfinite(p).all() or not np.isfinite(g).all():
        raise ValueError("Invalid coordinates")
    d = cdist(p, g)
    if not d.size:
        return np.empty(0, int), np.empty(0, int)
    a, b = linear_sum_assignment(
        -(d <= radius).astype(float) * (min(d.shape) + 1) + np.minimum(d / radius, 1)
    )
    keep = d[a, b] <= radius
    return a[keep], b[keep]


def f1(tp, fp, fn):
    return dict(
        tp=int(tp),
        fp=int(fp),
        fn=int(fn),
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=tp / (tp + fn) if tp + fn else 0.0,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    )


def calibration(conf, correct, bins=15, adaptive=False):
    s = np.asarray(conf, float)
    y = np.asarray(correct, float)
    if not len(s):
        return dict(error=None, bins=[])
    if not np.isfinite(s).all() or ((s < 0) | (s > 1)).any():
        raise ValueError("Invalid confidence")
    edges = (
        np.unique(np.quantile(s, np.linspace(0, 1, bins + 1)))
        if adaptive
        else np.linspace(0, 1, bins + 1)
    )
    if len(edges) < 2:
        edges = np.array([0.0, 1.0])
    ix = np.clip(np.digitize(s, edges, right=False) - 1, 0, len(edges) - 2)
    rows = []
    for i in range(len(edges) - 1):
        k = ix == i
        rows.append(
            dict(
                n=int(k.sum()),
                confidence=float(s[k].mean()) if k.any() else 0.0,
                accuracy=float(y[k].mean()) if k.any() else 0.0,
            )
        )
    return dict(
        error=sum(r["n"] * abs(r["confidence"] - r["accuracy"]) for r in rows) / len(s),
        bins=rows,
    )


def discrimination(error, uncertainty):
    y = np.asarray(error, bool)
    u = np.asarray(uncertainty, float)
    if len(y) != len(u) or not np.isfinite(u).all():
        raise ValueError("Invalid score population")
    valid = len(np.unique(y)) == 2
    return dict(
        n=len(y),
        errors=int(y.sum()),
        auroc=float(roc_auc_score(y, u)) if valid else None,
        ks=float(ks_2samp(u[y], u[~y]).statistic) if valid else None,
    )


def morphology(mask):
    from skimage.measure import regionprops, perimeter_crofton

    m = np.asarray(mask, bool)
    y, x = np.nonzero(m)
    area = len(x)
    per = float(perimeter_crofton(m, directions=4))
    out = dict(
        area=area,
        perimeter=per,
        valid=False,
        border=bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()),
    )
    if area < 5 or per <= 0:
        return out
    ev = np.linalg.eigvalsh(np.cov(np.c_[x, y], rowvar=False, bias=True))
    if ev[0] <= 1e-10:
        return out
    out.update(
        valid=True,
        circularity=4 * np.pi * area / per**2,
        elongation=float(np.sqrt(ev[1] / ev[0])),
        solidity=float(regionprops(m.astype(np.uint8))[0].solidity),
    )
    return out


def evaluate(manifest, out, model_id, cohort="matched", metric="standard"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    source = Path(manifest)
    data = json.loads(source.read_text())
    spec = registry()[model_id]
    ids = [c["id"] for c in spec["classes"]]
    radius = spec["matching_radius"]
    det = np.zeros(3, int)
    terms = {k: np.zeros(5, int) for k in ids}
    records = []
    morph = []
    images = []
    seen = set()
    provenance = None
    for row in data["images"]:
        if row["id"] in seen:
            raise ValueError("Duplicate evaluation image ID")
        seen.add(row["id"])
        pred = json.loads((source.parent / row["prediction"]).read_text())
        gt = json.loads((source.parent / row["ground_truth"]).read_text())
        cells = pred["cells"]
        p = np.array([[c["x"], c["y"]] for c in cells], float).reshape(-1, 2)
        g = np.asarray(gt["points"], float).reshape(-1, 2)
        gc = np.asarray(gt["classes"], int)
        pc = np.array([c["category_id"] for c in cells], int)
        if (
            len(g) != len(gc)
            or not np.isin(gc, ids).all()
            or not np.isin(pc, ids).all()
        ):
            raise ValueError("GT/prediction class mapping mismatch")
        if pred["model"] != model_id:
            raise ValueError("Mixed model predictions")
        identity = (
            pred.get("model_sha256"),
            pred.get("threshold"),
            pred.get("nms_radius"),
        )
        if provenance is None:
            provenance = identity
        elif provenance != identity:
            raise ValueError("Mixed checkpoint hashes or postprocessing protocols")
        if pred.get("classes") and [c["id"] for c in pred["classes"]] != ids:
            raise ValueError("Prediction probability class order mismatch")
        q = np.asarray([c["probabilities"] for c in cells], float).reshape(-1, len(ids))
        s = np.asarray([c["score"] for c in cells])
        cov = np.asarray([c["covariance_pixel2"] for c in cells]).reshape(-1, 2, 2)
        u = scores(s, q, cov)
        pi, gi = match(p.astype(int) if spec["integer_matching"] else p, g, radius)
        owner = np.full(len(p), -1, int)
        owner[pi] = gi
        matched = owner >= 0
        correct = np.zeros(len(p), bool)
        correct[pi] = pc[pi] == gc[gi]
        residual = np.full(len(p), np.nan)
        residual[pi] = np.linalg.norm(p[pi] - g[gi], axis=1)
        det += np.array([len(pi), len(p) - len(pi), len(g) - len(gi)])
        images.append(
            dict(
                id=row["id"],
                predictions=len(p),
                gt=len(g),
                matched=len(pi),
                fp=len(p) - len(pi),
                fn=len(g) - len(gi),
                model_sha256=pred.get("model_sha256"),
                threshold=pred.get("threshold"),
            )
        )
        for k in ids:
            tp = int(((pc[pi] == k) & (gc[gi] == k)).sum())
            fp = int(((pc[pi] == k) & (gc[gi] != k)).sum())
            fn = int(((pc[pi] != k) & (gc[gi] == k)).sum())
            up = int((pc == k).sum()) - int((pc[pi] == k).sum())
            ug = int((gc == k).sum()) - int((gc[gi] == k).sum())
            terms[k] += np.array([tp, fp, fn, up, ug])
        for i, c in enumerate(cells):
            records.append(
                dict(
                    image=row["id"],
                    prediction_id=c["id"],
                    matched=bool(matched[i]),
                    correct_class=bool(correct[i]) if matched[i] else None,
                    error_px=float(residual[i]) if matched[i] else None,
                    score=float(s[i]),
                    class_confidence=float(q[i].max()),
                    **{k: float(v[i]) for k, v in u.items()}
                )
            )
        if row.get("instance_masks"):
            masks = np.load(source.parent / row["instance_masks"], allow_pickle=False)
            if len(masks) != len(g) or masks.ndim != 3:
                raise ValueError("Masks must be N×H×W in GT point order")
            for i, j in zip(pi, gi):
                m = morphology(masks[j])
                m.update(
                    image=row["id"],
                    category=int(gc[j]),
                    error_px=float(residual[i]),
                    dispersion=float(u["localization"][i]),
                    interior20=bool(
                        (g[j] > 20).all()
                        and g[j, 0] < masks.shape[2] - 20
                        and g[j, 1] < masks.shape[1] - 20
                    ),
                )
                morph.append(m)
    if not images:
        raise ValueError("No images")
    summary = dict(
        model=model_id,
        fold=data.get("fold"),
        seed=data.get("seed"),
        population=cohort,
        matching_radius=radius,
        integer_matching=spec["integer_matching"],
        localization_residual="floating exported centre against GT, original pixels",
        localization_score="sqrt(lambda_max(Sigma_pixel2))",
        detection=f1(*det),
        classification={},
    )
    for k, (tp, fp, fn, up, ug) in terms.items():
        summary["classification"][str(k)] = dict(
            **f1(
                tp,
                (2 if metric == "pannuke_weighted" else 1) * fp + up,
                (2 if metric == "pannuke_weighted" else 1) * fn + ug,
            ),
            confusion_fp=int(fp),
            confusion_fn=int(fn),
            unmatched_fp=int(up),
            unmatched_fn=int(ug)
        )
    summary["checkpoint_sha256"] = provenance[0]
    summary["threshold"] = provenance[1]
    summary["nms_radius"] = provenance[2]
    summary["registry_config"] = spec
    summary["classification_metric"] = metric
    summary["macro_f1"] = float(
        np.mean([r["f1"] for r in summary["classification"].values()])
    )
    a = [r for r in records if r["matched"]]
    loc = [r for r in a if cohort == "matched" or r["correct_class"]]
    events = {}
    for name, rows, confidence, truth, uncertainty in [
        ("detection", records, "score", "matched", "detection"),
        ("classification", a, "class_confidence", "correct_class", "classification"),
    ]:
        ss = [r[confidence] for r in rows]
        yy = [r[truth] for r in rows]
        uu = [r[uncertainty] for r in rows]
        summary[name + "_calibration"] = dict(
            ece=calibration(ss, yy), ace=calibration(ss, yy, adaptive=True)
        )
        summary[name + "_error"] = discrimination(np.logical_not(yy), uu)
        events[name] = (np.logical_not(yy), np.asarray(uu))
    for cutoff in [6, 8]:
        y = np.array([r["error_px"] > cutoff for r in loc])
        u = np.array([r["localization"] for r in loc])
        summary["localization_" + str(cutoff)] = discrimination(y, u)
        events["localization_" + str(cutoff)] = (y, u)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, (y, u) in events.items():
        fig, ax = plt.subplots()
        for val, label in [(False, "Correct / within tolerance"), (True, "Error")]:
            z = np.sort(u[y == val])
            ax.step(
                z, np.arange(1, len(z) + 1) / max(1, len(z)), where="post", label=label
            )
        ax.set(
            xlabel=(
                "Maximum directional SD (px)"
                if name.startswith("localization")
                else "Uncertainty"
            ),
            ylabel="Empirical CDF",
            title=name,
        )
        ax.legend()
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(out / (name + "-ecdf." + ext), dpi=180)
        plt.close(fig)
    for name in ["detection", "classification"]:
        bins = summary[name + "_calibration"]["ece"]["bins"]
        bins = [r for r in bins if r["n"]]
        fig, ax = plt.subplots()
        ax.plot([r["confidence"] for r in bins], [r["accuracy"] for r in bins], "o-")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set(
            xlabel="Confidence",
            ylabel="Observed accuracy",
            title=name,
            xlim=(0, 1),
            ylim=(0, 1),
        )
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(out / (name + "-reliability." + ext), dpi=180)
        plt.close(fig)
    if morph:
        import pandas as pd
        from scipy.stats import rankdata

        df = pd.DataFrame(morph)
        df.to_csv(out / "morphology.csv", index=False)
        subset = df[df.valid & ~df.border & df.interior20]
        assoc = []
        if len(subset) >= 5:
            Z = np.column_stack(
                [
                    np.ones(len(subset)),
                    np.log(subset.area),
                    pd.get_dummies(subset.category, drop_first=True).to_numpy(),
                ]
            )
            for feature in ["circularity", "elongation", "solidity"]:
                for target in ["error_px", "dispersion"]:
                    x = rankdata(subset[feature])
                    y = rankdata(subset[target])
                    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
                    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
                    val = (
                        float(np.corrcoef(rx, ry)[0, 1])
                        if min(rx.std(), ry.std()) > 1e-12
                        else None
                    )
                    assoc.append(
                        dict(
                            feature=feature,
                            target=target,
                            n=len(subset),
                            adjusted_rank_correlation=val,
                            adjustment="log area and GT class; interior20 and non-truncated masks; descriptive, no iid p-values",
                        )
                    )
        summary["morphology_associations"] = assoc
    for name, rr in [("per_prediction", records), ("per_image", images)]:
        with (out / (name + ".csv")).open("w", newline="") as f:
            if rr:
                w = csv.DictWriter(f, fieldnames=rr[0])
                w.writeheader()
                w.writerows(rr)
    (out / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary
