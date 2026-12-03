# Deployment

The application needs a Python/PyTorch backend. GitHub Pages alone cannot run it. This repository serves the frontend and API from one origin, without a frontend build pipeline. Default execution:

```bash
speedycell serve --weights-config local-weights.json --device cpu
```

Open http://127.0.0.1:8765. The README Launch app button opens this local address. Local execution is the intended delivery; no hosted service is required.

For GPU,use `--device cuda` with a matching PyTorch CUDA installation. Start with one inference worker; model loading caches one architecture at a time. Batch1/native tiling bounds memory. Measure hardware-specific limits before opening public access; no universal latency or VRAM guarantee is made.

For a remote deployment use a host you control,HTTPS termination,and a long shared pilot access token:

```bash
export SPEEDYCELL_ACCESS_TOKEN='replace-with-a-random-secret-at-least-24-characters'
speedycell serve --host 0.0.0.0 --port 8765 --weights-config local-weights.json
```

Never commit the token. Users enter it in Server access; it is kept only in the page memory. The API requires it on remote deployments plus a per-process CSRF token for writes. No permissive CORS. This is a small trusted-user pilot, not a multi-tenant identity system. Before anonymous public operation add deployment-level authentication,rate limiting,TLS,request timeouts and resource limits. Images are processed on the backend, not in the browser. Restrict access when using patient images.

Container example:

```bash
docker build -t speedycell .
docker run --rm -p 127.0.0.1:8765:8765 --env SPEEDYCELL_ACCESS_TOKEN -v "$PWD/weights:/weights:ro" -v "$PWD/local-weights.json:/app/local-weights.json:ro" speedycell --weights-config /app/local-weights.json
```

Use container-visible paths in the weights configuration. Docker build and hosted deployment are separate from local Python validation; check release status. No billing or hosting service is enabled by this repository.
