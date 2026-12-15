# ai-film-studio-vast

Slim Vast.ai GPU worker image for the AI Film Studio LTX render service.
Split out of the main `ai-film-studio` repo so the GHCR package
`ghcr.io/dibyendufx/ai-film-studio-vast` can be **public** (Vast hosts pull
anonymously), while the main repo stays private.

## Contents

- `Dockerfile.vast` — python:3.12-slim + ffmpeg/git/curl, torch + worker deps.
  **No weights baked in** (option c): LTX weights prefetch at container
  startup via `hf_xet` high-performance transfer, exact `.safetensors` only.
- `vast_worker.py` — FastAPI LTX worker (`/healthz`, `/render`), startup
  weight prefetch in a daemon thread.
- `requirements-vast.txt` — diffusers/huggingface_hub/hf-xet + worker deps.
- `.github/workflows/vast-worker.yml` — builds+pushes
  `ghcr.io/dibyendufx/ai-film-studio-vast:latest` and `:sha-<commit>` on
  pushes to `main` touching the worker files.

## Publish steps (one-time)

1. Create this repo on GitHub as empty (no README), then:
   `git remote add origin https://github.com/DibyenduFX/ai-film-studio-vast.git && git push -u origin main`
2. Wait for the Actions build to finish.
3. GitHub → Packages → `ai-film-studio-vast` → Package settings →
   **Change visibility → Public**.
4. Verify anonymous pull works, then point the main repo's
   `VAST_WORKER_IMAGE` env at `ghcr.io/dibyendufx/ai-film-studio-vast:latest`.

## Runtime env

- `HF_TOKEN` — for gated/private HF weights (passed by the provisioner)
- `HF_XET_HIGH_PERFORMANCE=1` — set in the image
- `VAST_WORKER_TOKEN` — optional shared secret for `/render`
