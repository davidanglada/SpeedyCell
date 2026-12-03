import json
import numpy as np
import pytest
import torch
from speedycell.uncertainty import scores, transform
from speedycell.postprocess import nms, anchors
from speedycell.evaluation import (
    match,
    calibration,
    discrimination,
    morphology,
    evaluate,
)
from speedycell.assignment import assign_local
from speedycell.model import SpeedyCell
from speedycell.training import loss


def test_uncertainty_units_and_zeros():
    q = np.array([[1.0, 0.0], [0.5, 0.5]])
    s = scores([0.8, 0.2], q, np.array([[[4, 0], [0, 9]], [[1, 0], [0, 1]]]))
    np.testing.assert_allclose(s["detection"], [0.2, 0.8])
    np.testing.assert_allclose(s["classification"], [0, 1])
    np.testing.assert_allclose(s["localization"], [3, 1])
    p, c = transform([[1, 2]], np.array([np.eye(2)]), (2, 3), (10, 20))
    np.testing.assert_equal(p, [[12, 26]])
    np.testing.assert_equal(c, [[[4, 0], [0, 9]]])
    with pytest.raises(ValueError):
        scores([0.2], [[0.2, 0.2]], np.array([np.eye(2)]))
    with pytest.raises(ValueError):
        scores([0.2], [[0.5, 0.5]], np.array([[[-1, 0], [0, 1]]]))


def test_matching_duplicates_empty_boundary():
    p, g = match([[0, 0], [0, 0], [16, 0]], [[0, 0], [20, 0]], 4)
    assert len(p) == 2 and len(set(g)) == 2
    assert len(match([], [[0, 0]], 12)[0]) == 0
    assert len(match([[12, 0]], [[0, 0]], 12)[0]) == 1
    assert len(match([[12.01, 0]], [[0, 0]], 12)[0]) == 0
    # Max cardinality before distance: feasible pairing of both points exists.
    assert len(match([[0, 0], [2, 0]], [[1, 0], [-1, 0]], 1.1)[0]) == 2


def test_nms_tie_and_radius():
    np.testing.assert_equal(
        nms(np.array([[0, 0], [1, 0], [8, 0]]), np.array([0.5, 0.5, 0.5]), 0.5, 8),
        [0, 2],
    )


def test_calibration():
    assert calibration([0.5] * 10, [0, 1] * 5, adaptive=True)["error"] == 0
    assert calibration([], [])["error"] is None
    assert discrimination([False, False], [0.2, 0.7])["auroc"] is None
    assert abs(calibration([0.8] * 10, [1] * 10, adaptive=True)["error"] - 0.2) < 1e-12


def test_coordinate_roundtrip():
    p = np.array([[0, 0], [3.25, 8.75], [63, 63]], np.float32)
    t = assign_local(p, np.zeros(256), grid=16, size=64, ensure_coverage=True)
    k = t["labels"] == 1
    np.testing.assert_allclose(
        (anchors(64, 64)[k] + t["offsets"][k]) * 4 - 0.5, p[t["gt_index"][k]], atol=1e-6
    )


def test_losses_gradients_and_reload(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(17)
    m = SpeedyCell().train()
    x = torch.rand(2, 3, 64, 64)
    o = m(x)
    t = assign_local(
        [[20, 20], [40, 40]], np.zeros(256), grid=16, size=64, ensure_coverage=True
    )
    one = {k: v[:1] for k, v in o.items()}
    v = loss(m, one, t, np.array([1, 2]), [1, 2], 64, 10)
    v.backward()
    assert torch.isfinite(v)
    assert all(
        torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None
    )
    torch.save(m.state_dict(), tmp_path / "state.pt")
    m2 = SpeedyCell()
    m2.load_state_dict(torch.load(tmp_path / "state.pt", weights_only=True))
    m.eval()
    m2.eval()
    with torch.no_grad():
        torch.testing.assert_close(m(x)["offset"], m2(x)["offset"], rtol=0, atol=0)


def test_morphology():
    mask = np.zeros((30, 30), bool)
    mask[5:15, 5:15] = True
    r = morphology(mask)
    assert (
        r["area"] == 100
        and r["valid"]
        and r["solidity"] == 1
        and abs(r["elongation"] - 1) < 1e-8
    )


def test_evaluation_empty_and_class_errors(tmp_path):
    pred = {
        "model": "bcdata-resnext-v1",
        "model_sha256": "test-only",
        "threshold": 0.5,
        "cells": [
            {
                "id": 1,
                "x": 5,
                "y": 5,
                "category_id": 2,
                "score": 0.9,
                "probabilities": [0.1, 0.9],
                "covariance_pixel2": [[4, 0], [0, 9]],
            },
            {
                "id": 2,
                "x": 80,
                "y": 80,
                "category_id": 1,
                "score": 0.6,
                "probabilities": [0.6, 0.4],
                "covariance_pixel2": [[1, 0], [0, 1]],
            },
        ],
    }
    (tmp_path / "p.json").write_text(json.dumps(pred))
    (tmp_path / "g.json").write_text(
        json.dumps({"points": [[5, 5], [40, 40]], "classes": [1, 2]})
    )
    (tmp_path / "m.json").write_text(
        json.dumps(
            {
                "fold": 0,
                "seed": 17,
                "images": [
                    {"id": "test", "prediction": "p.json", "ground_truth": "g.json"}
                ],
            }
        )
    )
    r = evaluate(tmp_path / "m.json", tmp_path / "out", "bcdata-resnext-v1")
    assert (
        r["detection"]["tp"] == 1
        and r["detection"]["fp"] == 1
        and r["detection"]["fn"] == 1
    )
    assert r["classification_error"]["errors"] == 1
    assert r["localization_6"]["errors"] == 0


def test_imported_scores_must_match():
    from speedycell.uncertainty import validate_originals

    r = dict(
        id=1,
        x=2,
        y=3,
        score=0.8,
        probabilities=[1.0, 0.0],
        category_id=1,
        covariance_pixel2=[[4.0, 0.0], [0.0, 9.0]],
        uncertainty={"detection": 0.2, "classification": 0.0, "localization": 3.0},
    )
    validate_originals([r], [1, 2], 20, 20)
    r["uncertainty"]["localization"] = 4.0
    with pytest.raises(ValueError):
        validate_originals([r], [1, 2], 20, 20)
    with pytest.raises(ValueError):
        scores([[0.8]], [[1.0, 0.0]], np.array([np.eye(2)]))
