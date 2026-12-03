"""One definition for API, CLI and evaluation. Covariance is in original pixel²."""

import numpy as np


def scores(p, q, covariance):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    s = np.asarray(covariance, dtype=float)
    if (
        p.ndim != 1
        or q.ndim != 2
        or q.shape[1] < 2
        or q.shape[0] != len(p)
        or s.shape != (len(p), 2, 2)
    ):
        raise ValueError("Incompatible uncertainty shapes")
    if not all(np.isfinite(a).all() for a in (p, q, s)):
        raise ValueError("Nonfinite model outputs")
    if (
        (p < 0).any()
        or (p > 1).any()
        or (q < 0).any()
        or not np.allclose(q.sum(1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid probabilities")
    if not np.allclose(s, s.swapaxes(-1, -2), atol=1e-5):
        raise ValueError("Nonsymmetric covariance")
    eig = np.linalg.eigvalsh((s + s.swapaxes(-1, -2)) * 0.5)
    if (eig < -1e-6).any():
        raise ValueError("Covariance is not positive semidefinite")
    entropy = -(q * np.log(np.maximum(q, np.finfo(float).tiny))).sum(1) / np.log(
        q.shape[1]
    )
    return dict(
        detection=1 - p,
        classification=np.clip(entropy, 0, 1),
        localization=np.sqrt(np.maximum(eig[:, -1], 0)),
    )


def transform(points, covariance, scale=(1.0, 1.0), translation=(0.0, 0.0)):
    A = np.diag(scale)
    return np.asarray(points) @ A.T + translation, A @ np.asarray(covariance) @ A.T


def validate_originals(records, class_ids, width, height):
    """Validate imported original outputs using the same inference score formulas.

    This checks internal consistency, not authenticity or model provenance.
    """
    if len(set(class_ids)) != len(class_ids) or len(class_ids) < 2:
        raise ValueError("Invalid original classifier schema")
    if not records:
        return
    p = np.asarray([r["score"] for r in records], float)
    q = np.asarray([r["probabilities"] for r in records], float)
    covariance = np.asarray([r["covariance_pixel2"] for r in records], float)
    calculated = scores(p, q, covariance)
    if q.shape[1] != len(class_ids):
        raise ValueError("Probability class count mismatch")
    seen = set()
    for i, record in enumerate(records):
        if record["id"] in seen:
            raise ValueError("Duplicate original ID")
        seen.add(record["id"])
        x, y = record["x"], record["y"]
        if not (
            np.isfinite(x) and np.isfinite(y) and 0 <= x < width and 0 <= y < height
        ):
            raise ValueError("Original centre outside image")
        if record["category_id"] != class_ids[int(q[i].argmax())]:
            raise ValueError("Original class contradicts original probabilities")
        for name, values in calculated.items():
            value = record["uncertainty"][name]
            if not np.isfinite(value) or not np.isclose(
                value, values[i], atol=1e-6, rtol=1e-5
            ):
                raise ValueError(
                    "Imported uncertainty contradicts original model outputs"
                )
