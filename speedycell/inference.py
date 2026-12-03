import json, time, threading
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .model import SpeedyCell
from .registry import registry, checksum, download
from .postprocess import anchors, nms
from .uncertainty import scores


class Cancelled(Exception):
    pass


class Engine:
    def __init__(self, weights=None, device="cpu"):
        self.models = registry()
        self.weights = weights or {}
        self.device = torch.device(device)
        self.loaded = None
        self.loaded_id = None
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def available(self, name):
        return name in self.weights and Path(self.weights[name]).is_file()

    def load(self, name):
        if name not in self.models:
            raise ValueError("Unknown model")
        if not self.available(name):
            raise ValueError("Model not available: configure local checkpoint weights")
        if self.loaded_id != name:
            self.loaded = None
            self.loaded_id = None
            spec = self.models[name]
            path = self.weights[name]
            digest = checksum(path)
            allowed = [spec["sha256"], spec["source_sha256"]]
            if digest not in allowed:
                raise ValueError("Checkpoint checksum is not registered for this model")
            # Historical files contain trusted optimizer metadata. Only exact audited source hashes allow this path.
            ck = torch.load(
                path, map_location="cpu", weights_only=(digest != spec["source_sha256"])
            )
            state = ck.get("state_dict", ck.get("model", ck))
            model = SpeedyCell(
                spec["encoder"], [c["id"] for c in spec["classes"]], spec["head_layout"]
            )
            model.load_state_dict(state, strict=True)
            self.loaded = model.to(self.device).eval()
            self.loaded_id = name
            self.digest = digest
        return self.loaded

    @torch.inference_mode()
    def native(self, image, name, threshold=None):
        info = self.models[name]
        size = info["size"]
        if image.size != (size, size):
            raise ValueError("Native patch size mismatch")
        th = info["threshold"] if threshold is None else float(threshold)
        if not np.isfinite(th) or not 0 <= th <= 1:
            raise ValueError("Threshold must be between0 and1")
        model = self.load(name)
        x = (
            torch.from_numpy(np.array(image.convert("RGB"), copy=True))
            .permute(2, 0, 1)[None]
            .float()
            .to(self.device)
            / 255
        )
        o = model(x)
        p = ((anchors(size, size) + o["offset"][0].cpu().numpy()) * 4 - 0.5).clip(
            0, size - 1
        )
        s = o["logit"][0].sigmoid().cpu().numpy()
        ix = nms(p, s, th, info["nms_radius"])
        p = p[ix]
        s = s[ix]
        cov = o["covariance"][0].cpu().numpy()[ix] * 16
        q = (
            model.classify(
                o, torch.as_tensor(p, dtype=torch.float32, device=self.device)
            )
            .softmax(-1)
            .cpu()
            .numpy()
        )
        u = scores(s, q, cov)
        cl = np.array([c["id"] for c in info["classes"]])
        return [
            dict(
                id=i + 1,
                x=float(v[0]),
                y=float(v[1]),
                category_id=int(cl[q[i].argmax()]),
                score=float(s[i]),
                probabilities=q[i].tolist(),
                uncertainty={k: float(z[i]) for k, z in u.items()},
                covariance_pixel2=cov[i].tolist(),
            )
            for i, v in enumerate(p)
        ]

    def predict(self, image, name, threshold=None, progress=None, cancel=None):
        if name not in self.models:
            raise ValueError("Unknown model")
        w, h = image.size
        if min(w, h) < 1 or max(w, h) > 4096:
            raise ValueError("Image limit:4096×4096 pixels")
        size = self.models[name]["size"]
        stride = size - 32

        def starts(n):
            return [0] if n <= size else list(range(0, n - size, stride)) + [n - size]

        tiles = [(x, y) for y in starts(h) for x in starts(w)]
        cells = []
        im = np.array(image.convert("RGB"))
        start = time.perf_counter()
        for j, (x, y) in enumerate(tiles):
            if cancel and cancel.is_set():
                raise Cancelled("Inference cancelled")
            a = im[y : y + size, x : x + size]
            hh, ww = a.shape[:2]
            a = np.pad(
                a,
                ((0, size - hh), (0, size - ww), (0, 0)),
                mode="reflect" if min(hh, ww) > 1 else "edge",
            )
            cc = self.native(Image.fromarray(a), name, threshold)
            for c in cc:
                if c["x"] >= ww or c["y"] >= hh:
                    continue
                c["x"] += x
                c["y"] += y
                cells.append(c)
            if progress:
                progress((j + 1) / len(tiles))
        if cancel and cancel.is_set():
            raise Cancelled("Inference cancelled")
        if cells and len(tiles) > 1:
            ix = nms(
                np.array([[c["x"], c["y"]] for c in cells]),
                np.array([c["score"] for c in cells]),
                0,
                self.models[name]["nms_radius"],
            )
            cells = [cells[i] for i in ix]
        for i, c in enumerate(cells):
            c["id"] = i + 1
        return dict(
            schema_version=1,
            software_version="0.1.0",
            device=str(self.device),
            precision="FP32",
            model=name,
            model_sha256=self.digest,
            width=w,
            height=h,
            classes=self.models[name]["classes"],
            threshold=(
                self.models[name]["threshold"] if threshold is None else threshold
            ),
            nms_radius=self.models[name]["nms_radius"],
            cells=cells,
            elapsed_ms=(time.perf_counter() - start) * 1000,
            tiling=dict(tiles=len(tiles), size=size, overlap=32, resize=False),
            units=dict(
                coordinates="original pixels",
                covariance="original pixels squared",
                localization_uncertainty="maximum directional standard deviation, pixels",
            ),
        )
