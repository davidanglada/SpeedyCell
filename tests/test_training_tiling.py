"""Controlled fixtures exercise training and tiling, never scientific results."""

import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from speedycell.inference import Engine
from speedycell import training


def test_tile_coordinates_covariance_and_padding():
    engine = Engine()
    name = "pannuke-resnext-v1"
    engine.digest = "controlled-fixture"

    def native(image, model, threshold):
        return [
            dict(
                id=1,
                x=20.0,
                y=20.0,
                category_id=1,
                score=0.9,
                probabilities=[1.0, 0.0, 0.0, 0.0, 0.0],
                covariance_pixel2=[[4.0, 1.0], [1.0, 9.0]],
                uncertainty={
                    "detection": 0.1,
                    "classification": 0.0,
                    "localization": 3.0,
                },
            )
        ]

    engine.native = native
    r = engine.predict(Image.new("RGB", (480, 256)), name)
    assert [(p["x"], p["y"]) for p in r["cells"]] == [(20.0, 20.0), (244.0, 20.0)]
    assert all(p["covariance_pixel2"] == [[4.0, 1.0], [1.0, 9.0]] for p in r["cells"])
    assert engine.predict(Image.new("RGB", (10, 10)), name)["cells"] == []


def test_training_resume(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    from speedycell.registry import registry

    specs = registry()
    name = "bcdata-resnext-v1"
    specs[name]["size"] = 64
    monkeypatch.setattr(training, "registry", lambda: specs)
    Image.fromarray(
        np.random.default_rng(4).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    ).save(tmp_path / "tile.png")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "train": [
                    {
                        "image": "tile.png",
                        "points": [[20, 20], [40, 40]],
                        "classes": [1, 2],
                    }
                ]
            }
        )
    )
    cfg = {
        "model": name,
        "manifest": "manifest.json",
        "output": "run",
        "seed": 17,
        "epochs": 2,
        "effective_batch": 1,
        "augment": True,
    }
    path = tmp_path / "train.json"
    path.write_text(json.dumps(cfg))
    save = torch.save

    class Interrupted(Exception):
        pass

    def stop_after_epoch1(obj, dest):
        save(obj, dest)
        if Path(dest).name == "last.pt" and obj["epoch"] == 1:
            raise Interrupted()

    monkeypatch.setattr(torch, "save", stop_after_epoch1)
    try:
        training.train(path)
    except Interrupted:
        pass
    else:
        raise AssertionError("Expected controlled interruption")
    monkeypatch.setattr(torch, "save", save)
    cfg["resume"] = "run/last.pt"
    path.write_text(json.dumps(cfg))
    training.train(path)
    ck = torch.load(tmp_path / "run/final.pt", weights_only=True)
    assert ck["epoch"] == 2 and len(ck["history"]) == 2
    assert all(np.isfinite(row["loss"]) for row in ck["history"])
