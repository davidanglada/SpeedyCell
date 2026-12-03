"""Same-origin web app and bounded in-memory inference jobs; no image persistence."""

import base64, io, json, os, secrets, threading, time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from PIL import Image, UnidentifiedImageError
from .inference import Engine, Cancelled

WEB = Path(__file__).with_name("web")


def serve(weights, device="cpu", host="127.0.0.1", port=8765):
    engine = Engine(weights, device)
    token = secrets.token_urlsafe(32)
    access = os.environ.get("SPEEDYCELL_ACCESS_TOKEN", "")
    if host not in ("127.0.0.1", "localhost", "::1") and len(access) < 24:
        raise ValueError(
            "Remote serving requires SPEEDYCELL_ACCESS_TOKEN of at least24 characters and HTTPS reverse proxy"
        )
    jobs = {}
    lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=1)

    def work(job, im, model, th):
        job["status"] = "running"
        try:
            result = engine.predict(
                im, model, th, lambda p: job.update(progress=p), job["cancel"]
            )
            job.update(status="complete", result=result)
        except Cancelled:
            job["status"] = "cancelled"
        except Exception as e:
            job.update(status="error", error=str(e))
        job["finished"] = time.time()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data):
            raw = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def authorized(self):
            return not access or secrets.compare_digest(
                self.headers.get("X-Access-Token", ""), access
            )

        def do_GET(self):
            route = urlparse(self.path).path
            if route.startswith("/api/"):
                if not self.authorized():
                    return self.reply(
                        401, {"error": "Enter the deployment access token"}
                    )
                if route == "/api/config":
                    return self.reply(
                        200,
                        dict(
                            models={
                                k: dict(**v, available=engine.available(k))
                                for k, v in engine.models.items()
                            },
                            csrf=token,
                            device=str(engine.device),
                        ),
                    )
                if route.startswith("/api/jobs/"):
                    job = jobs.get(route.rsplit("/", 1)[1])
                    if not job:
                        return self.reply(404, {"error": "Job expired or unknown"})
                    return self.reply(
                        200,
                        {
                            k: v
                            for k, v in job.items()
                            if k not in ("cancel", "finished")
                        },
                    )
                return self.reply(404, {"error": "Not found"})
            files = {
                "/": "index.html",
                "/index.html": "index.html",
                "/app.js": "app.js",
                "/style.css": "style.css",
            }
            if route not in files:
                return self.reply(404, {"error": "Not found"})
            p = WEB / files[route]
            raw = p.read_bytes()
            self.send_response(200)
            self.send_header(
                "Content-Type",
                {
                    "html": "text/html; charset=utf-8",
                    "js": "text/javascript",
                    "css": "text/css",
                }[p.suffix[1:]],
            )
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            if not self.authorized() or self.headers.get("X-CSRF-Token") != token:
                return self.reply(403, {"error": "Unauthorized request"})
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                return self.reply(403, {"error": "Origin mismatch"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 24_000_000:
                    raise ValueError("Payload limit24MB")
                body = json.loads(self.rfile.read(n))
                if self.path.startswith("/api/cancel/"):
                    j = jobs.get(self.path.rsplit("/", 1)[1])
                    if j:
                        j["cancel"].set()
                    return self.reply(200, dict(cancel_requested=bool(j)))
                if self.path == "/api/validate-originals":
                    from .uncertainty import validate_originals

                    validate_originals(
                        body["originals"],
                        body["class_ids"],
                        body["width"],
                        body["height"],
                    )
                    return self.reply(
                        200, {"valid": True, "authenticity_verified": False}
                    )
                if self.path != "/api/predict":
                    return self.reply(404, {"error": "Not found"})
                name = body["model"]
                if name not in engine.models or not engine.available(name):
                    raise ValueError("Model not available: configure local weights")
                im = Image.open(
                    io.BytesIO(
                        base64.b64decode(body["image"].split(",")[-1], validate=True)
                    )
                )
                if im.format not in ("PNG", "JPEG", "TIFF", "WEBP"):
                    raise ValueError("Supported formats:PNG,JPEG,TIFF,WebP")
                if max(im.size) > 4096:
                    raise ValueError("Image limit4096 pixels per side")
                im = im.convert("RGB")
                th = float(body.get("threshold", engine.models[name]["threshold"]))
                if not 0 <= th <= 1:
                    raise ValueError("Invalid threshold")
                with lock:
                    for k in list(jobs):
                        if jobs[k].get("finished", float("inf")) < time.time() - 3600:
                            del jobs[k]
                    if (
                        sum(j["status"] in ("queued", "running") for j in jobs.values())
                        >= 4
                    ):
                        raise ValueError("Inference queue full; retry later")
                    if len(jobs) >= 100:
                        done = next(
                            (
                                k
                                for k, j in jobs.items()
                                if j["status"] not in ("queued", "running")
                            ),
                            None,
                        )
                        if done:
                            del jobs[done]
                    ident = secrets.token_urlsafe(20)
                    j = dict(status="queued", progress=0, cancel=threading.Event())
                    jobs[ident] = j
                    pool.submit(work, j, im, name, th)
                self.reply(202, dict(job=ident))
            except (
                ValueError,
                KeyError,
                UnidentifiedImageError,
                Image.DecompressionBombError,
            ) as e:
                self.reply(400, dict(error=str(e)))
            except Exception:
                self.reply(500, dict(error="Request could not be processed"))

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"SpeedyCell: http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        pool.shutdown(wait=False, cancel_futures=True)
