# ai-film-studio-vast

Public GHCR image for the Story to Cinema Vast.ai LTX worker
(split from the private main repo so Vast hosts can pull it anonymously).

- `Dockerfile.vast` — slim image, **no baked weights**; LTX weights
  prefetch at startup via `hf_xet` (exact `.safetensors` only)
- `vast_worker.py` — FastAPI worker: `GET /healthz`, `POST /render`
- Image: `ghcr.io/dibyendufx/ai-film-studio-vast:latest` (+ `:sha-<commit>`)

Env: `HF_TOKEN` (gated weights), `VAST_WORKER_TOKEN` (optional `/render` secret).
