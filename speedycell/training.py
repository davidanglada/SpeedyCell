"""Portable point-supervised training. Explicit manifests, no semantic branch."""

import json, math, random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from .assignment import assign_local
from .postprocess import anchors, nms
from .model import SpeedyCell
from .registry import registry
from .evaluation import match, f1


def load_row(row, root, size, augment=False, rng=None):
    rgb = np.array(Image.open(root / row["image"]).convert("RGB"))
    p = np.asarray(row["points"], np.float32).reshape(-1, 2)
    c = np.asarray(row["classes"], int)
    if any(key in row for key in ("ignore_mask", "ignored_regions", "ignored_points")):
        raise ValueError(
            "Ignored supervision needs a dataset adapter; refusing to silently train on it"
        )
    if not np.isfinite(p).all() or (p < 0).any() or (p >= size).any():
        raise ValueError("Training points outside image or nonfinite")
    if rgb.shape != (size, size, 3) or len(p) != len(c):
        raise ValueError("Native image size/point classes mismatch; no silent resize")
    if augment:
        if rng.random() < 0.5:
            rgb = rgb[:, ::-1]
            p[:, 0] = size - 1 - p[:, 0]
        if rng.random() < 0.5:
            rgb = rgb[::-1]
            p[:, 1] = size - 1 - p[:, 1]
        for _ in range(int(rng.integers(4))):
            rgb = np.rot90(rgb)
            p = np.column_stack([p[:, 1], size - 1 - p[:, 0]])
    t = assign_local(
        p, np.zeros((size // 4) ** 2), grid=size // 4, size=size, ensure_coverage=True
    )
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()[None] / 255, t, p, c


def loss(model, o, t, classes, class_ids, size, epoch, class_weights=None):
    device = o["logit"].device
    labels = torch.as_tensor(t["labels"], device=device)[None]
    pos = labels == 1
    valid = labels >= 0
    bce = (
        F.binary_cross_entropy_with_logits(
            o["logit"], labels.clamp_min(0), reduction="none"
        )
        * valid
    ).sum() / pos.sum().clamp_min(1)
    if not pos.any():
        return (
            bce
            + (
                o["offset"].sum()
                + o["chol"].sum()
                + sum(p.sum() for p in model.classifier.parameters())
            )
            * 0
        )
    target = torch.as_tensor(t["offsets"], device=device)[None]
    w = torch.as_tensor(t["weights"], device=device)[None][pos]
    den = w.sum().clamp_min(1)
    mu = o["offset"][pos]
    L = o["chol"][pos]
    err = mu - target[pos]
    white = torch.linalg.solve_triangular(L, err[..., None], upper=False).squeeze(-1)
    nll = (
        math.log(2 * math.pi)
        + L.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        + 0.5 * white.square().sum(-1)
    )
    smooth = F.smooth_l1_loss(mu, target[pos], reduction="none").mean(-1)
    loc = ((4 * smooth + min(epoch / 10, 1) * nll) * w).sum() / den
    ix = np.flatnonzero(t["labels"] == 1)
    owner = t["gt_index"][ix]
    points = (
        (
            torch.as_tensor(anchors(size, size)[ix], device=device, dtype=torch.float32)
            + o["offset"][0, ix].detach()
        )
        * 4
        - 0.5
    ).clamp(0, size - 1)
    logits = model.classify(o, points)
    y = torch.as_tensor(
        [class_ids.index(int(classes[j])) for j in owner], device=device
    )
    weights = (
        torch.as_tensor(class_weights, device=device, dtype=torch.float32)
        if class_weights
        else None
    )
    ce = (F.cross_entropy(logits, y, weight=weights, reduction="none") * w).sum() / den
    return bce + loc + ce


@torch.inference_mode()
def validate(model, rows, root, spec, device):
    model.eval()
    ids = [c["id"] for c in spec["classes"]]
    terms = {k: np.zeros(3, int) for k in ids}
    for r in rows:
        x, t, g, gc = load_row(r, root, spec["size"])
        o = model(x.to(device))
        p = (
            (anchors(spec["size"], spec["size"]) + o["offset"][0].cpu().numpy()) * 4
            - 0.5
        ).clip(0, spec["size"] - 1)
        s = o["logit"][0].sigmoid().cpu().numpy()
        p = p[nms(p, s, spec["threshold"], spec["nms_radius"])]
        cl = np.asarray(ids)[
            model.classify(o, torch.as_tensor(p, device=device, dtype=torch.float32))
            .argmax(-1)
            .cpu()
            .numpy()
        ]
        pi, gi = match(
            p.astype(int) if spec["integer_matching"] else p, g, spec["matching_radius"]
        )
        for k in ids:
            tp = int(((cl[pi] == k) & (gc[gi] == k)).sum())
            terms[k] += np.array(
                [tp, int((cl == k).sum()) - tp, int((gc == k).sum()) - tp]
            )
    return float(np.mean([f1(*v)["f1"] for v in terms.values()]))


def train(config_path):
    cp = Path(config_path)
    cfg = json.loads(cp.read_text())
    root = cp.parent
    manifest = json.loads((root / cfg["manifest"]).read_text())
    spec = registry()[cfg["model"]]
    ids = [c["id"] for c in spec["classes"]]
    out = root / cfg["output"]
    out.mkdir(parents=True, exist_ok=bool(cfg.get("resume")))
    seed = cfg.get("seed", 17)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = cfg.get("device", "cpu")
    m = SpeedyCell(spec["encoder"], ids, spec["head_layout"]).to(device)
    if cfg.get("encoder_weights"):
        state = torch.load(
            root / cfg["encoder_weights"], map_location="cpu", weights_only=True
        )
        state = state.get("model", state)
        state = {
            k: v
            for k, v in state.items()
            if not k.startswith(("head.", "norm.", "fc.", "avgpool."))
        }
        m.encoder.load_state_dict(state, strict=True)
    opt = torch.optim.AdamW(
        m.parameters(),
        lr=cfg.get("lr", 1e-4),
        weight_decay=cfg.get("weight_decay", 0.002),
    )
    epochs = cfg.get("epochs", 100)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    start = 1
    best = -1
    history = []
    if cfg.get("resume"):
        ck = torch.load(root / cfg["resume"], map_location=device, weights_only=True)
        immutable = (
            "model",
            "seed",
            "epochs",
            "effective_batch",
            "lr",
            "weight_decay",
            "augment",
            "class_weights",
            "encoder_weights",
            "manifest",
        )
        if any(cfg.get(k) != ck["config"].get(k) for k in immutable):
            raise ValueError(
                "Resume configuration differs from saved optimization protocol"
            )
        m.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        sch.load_state_dict(ck["scheduler"])
        start = ck["epoch"] + 1
        best = ck["best"]
        history = ck["history"]
        torch.set_rng_state(ck["rng"].cpu())
    rows = manifest["train"]
    effective = cfg.get("effective_batch", 16)
    if not rows or effective < 1 or epochs < 1:
        raise ValueError("Empty training data or invalid training budget")
    for row in rows + manifest.get("validation", []):
        if not set(row["classes"]).issubset(ids):
            raise ValueError("Unknown training class")
    for epoch in range(start, epochs + 1):
        m.train()
        rng = np.random.default_rng(seed + epoch)
        order = rng.permutation(len(rows))
        total = 0
        for start_batch in range(0, len(order), effective):
            batch = order[start_batch : start_batch + effective]
            opt.zero_grad(set_to_none=True)
            for idx in batch:
                x, t, p, c = load_row(
                    rows[int(idx)], root, spec["size"], cfg.get("augment", True), rng
                )
                o = m(x.to(device))
                v = loss(
                    m, o, t, c, ids, spec["size"], epoch, cfg.get("class_weights")
                ) / len(batch)
                if not torch.isfinite(v):
                    raise FloatingPointError("Nonfinite loss")
                v.backward()
                total += float(v.detach())
            if any(
                p.grad is not None and not torch.isfinite(p.grad).all()
                for p in m.parameters()
            ):
                raise FloatingPointError("Nonfinite gradient")
            if cfg.get("gradient_clip"):
                torch.nn.utils.clip_grad_norm_(m.parameters(), cfg["gradient_clip"])
            opt.step()
        sch.step()
        metric = (
            validate(m, manifest["validation"], root, spec, device)
            if manifest.get("validation")
            else None
        )
        history.append(
            dict(
                epoch=epoch,
                loss=total / math.ceil(len(rows) / effective),
                validation_macro_f1=metric,
            )
        )
        improved = metric is not None and metric > best
        if improved:
            best = metric
        ck = dict(
            format="speedycell-state-dict-v1",
            state_dict=m.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=sch.state_dict(),
            epoch=epoch,
            best=best,
            history=history,
            rng=torch.get_rng_state(),
            config=cfg,
        )
        torch.save(ck, out / "last.pt")
        if improved:
            torch.save(ck, out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))
        print(history[-1], flush=True)
    torch.save(ck, out / "final.pt")
