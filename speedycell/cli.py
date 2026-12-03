import argparse, json
from pathlib import Path
from PIL import Image


def _run():
    p = argparse.ArgumentParser(prog="speedycell")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("models")
    q = sub.add_parser("download")
    q.add_argument("model")
    q.add_argument("--cache")
    q = sub.add_parser("infer")
    q.add_argument("image")
    q.add_argument("--model", required=True)
    q.add_argument("--weights", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    q.add_argument("--threshold", type=float)
    q = sub.add_parser("serve")
    q.add_argument("--weights-config")
    q.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    q.add_argument("--host", default="127.0.0.1")
    q.add_argument("--port", default=8765, type=int)
    q = sub.add_parser("evaluate")
    q.add_argument("manifest")
    q.add_argument("--model", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--cohort", choices=["matched", "correct_class"], default="matched")
    q.add_argument(
        "--class-metric", choices=["standard", "pannuke_weighted"], default="standard"
    )
    q = sub.add_parser("train")
    q.add_argument("config")
    q = sub.add_parser("convert-weights")
    q.add_argument("--model", required=True)
    q.add_argument("--input", required=True)
    q.add_argument("--output", required=True)
    a = p.parse_args()
    if a.command == "models":
        from .registry import registry

        print(json.dumps(registry(), indent=2))
    elif a.command == "download":
        from .registry import download

        print(download(a.model, a.cache))
    elif a.command == "infer":
        from .inference import Engine

        out = Path(a.output)
        if out.exists():
            raise FileExistsError("Refusing to overwrite predictions")
        r = Engine({a.model: a.weights}, a.device).predict(
            Image.open(a.image), a.model, a.threshold
        )
        out.write_text(json.dumps(r, indent=2, allow_nan=False))
    elif a.command == "serve":
        from .server import serve

        weights = {}
        if a.weights_config:
            path = Path(a.weights_config)
            weights = {
                k: str((path.parent / v).resolve())
                for k, v in json.loads(path.read_text()).items()
            }
        serve(weights, a.device, a.host, a.port)
    elif a.command == "evaluate":
        from .evaluation import evaluate

        print(
            json.dumps(
                evaluate(a.manifest, a.output, a.model, a.cohort, a.class_metric),
                indent=2,
            )
        )
    elif a.command == "convert-weights":
        import torch
        from .registry import registry, checksum
        from .model import SpeedyCell

        spec = registry()[a.model]
        if checksum(a.input) != spec["source_sha256"]:
            raise ValueError("Only the audited source checkpoint can be converted")
        dest = Path(a.output)
        if dest.exists():
            raise FileExistsError("Refusing to overwrite weights")
        ck = torch.load(a.input, map_location="cpu", weights_only=False)
        model = SpeedyCell(
            spec["encoder"], [c["id"] for c in spec["classes"]], spec["head_layout"]
        )
        model.load_state_dict(ck["model"], strict=True)
        torch.save(
            dict(format="speedycell-state-dict-v1", state_dict=model.state_dict()), dest
        )
        print(checksum(dest))
    elif a.command == "train":
        from .training import train

        train(a.config)


def main():
    import sys

    try:
        _run()
    except (ValueError, FileNotFoundError, FileExistsError, PermissionError) as exc:
        print(f"SpeedyCell: {exc}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
