import json, hashlib, os, urllib.request, tempfile
from pathlib import Path


def registry():
    return json.loads(Path(__file__).with_name("registry.json").read_text())


def checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def download(model_id, cache=None):
    spec = registry()[model_id]
    if not spec["url"] or not spec["sha256"]:
        raise ValueError(
            "Model not available: public weights URL and checksum are not configured. Supply local weights."
        )
    if not spec["url"].startswith("https://"):
        raise ValueError("Weights URL must use HTTPS")
    root = Path(cache or Path.home() / ".cache/speedycell")
    root.mkdir(parents=True, exist_ok=True)
    target = root / (model_id + ".pt")
    if target.exists() and checksum(target) == spec["sha256"]:
        return target
    fd, tmp = tempfile.mkstemp(dir=root, suffix=".partial")
    os.close(fd)
    try:
        with urllib.request.urlopen(spec["url"], timeout=60) as response, open(
            tmp, "wb"
        ) as out:
            for b in iter(lambda: response.read(1024 * 1024), b""):
                out.write(b)
        if checksum(tmp) != spec["sha256"]:
            raise ValueError(
                "Weights checksum mismatch (Drive may have returned a consent page)"
            )
        os.replace(tmp, target)
    finally:
        if Path(tmp).exists():
            Path(tmp).unlink()
    return target
