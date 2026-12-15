"""Vast.ai GPU worker for the LTX renderer (parallel backend to Modal).

Standalone FastAPI service mirroring modal_worker.render_clip's inference
core (shared components, CPU offload, VAE tiling, draft clamps, native
audio mux) without Modal/R2 coupling: callers pass presigned image URLs
and receive MP4 bytes, keeping all store credentials on the orchestrator.

Endpoints:
  GET  /healthz   -> {"status": "ok", "loaded": bool}
  POST /render    -> video/mp4 bytes   (requires X-Worker-Token when set)

Payload mirrors the queue_worker Modal job dict:
  {prompt, negative_prompt, width, height, num_frames, frame_rate,
   quality, init_image_url?, conditioning?: {mode, first_image_url,
   last_image_url}}
"""

from __future__ import annotations

import gc
import hmac
import logging
import os
import subprocess
import tempfile
import threading
import urllib.request
from typing import Any, Dict, Optional

from fastapi import FastAPI, Header, HTTPException, Response

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

MODEL_ID = os.getenv("LTX_MODEL_ID", "Lightricks/LTX-2.5-Diffusers")
RAW_W, RAW_H = 1920, 1088
TARGET_W, TARGET_H = 1920, 1080
FPS = 24

app = FastAPI(title="AI Film Studio Vast Worker")

_PIPES: Optional[Dict[str, Any]] = None
_LOAD_LOCK = threading.Lock()


def _load_pipes() -> Dict[str, Any]:
    global _PIPES
    if _PIPES is not None:
        return _PIPES
    with _LOAD_LOCK:
        if _PIPES is not None:
            return _PIPES
        import torch
        from diffusers import (
            LTX2ConditionPipeline,
            LTX2ImageToVideoPipeline,
            LTX2Pipeline,
        )

        t2v_pipe = LTX2Pipeline.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            token=os.environ.get("HF_TOKEN"),
        )
        if hasattr(t2v_pipe, "vae") and hasattr(t2v_pipe.vae, "enable_tiling"):
            t2v_pipe.vae.enable_tiling()
        i2v_pipe = LTX2ImageToVideoPipeline(**t2v_pipe.components)
        condition_pipe = LTX2ConditionPipeline(**t2v_pipe.components)
        if hasattr(t2v_pipe, "enable_model_cpu_offload"):
            t2v_pipe.enable_model_cpu_offload()
        _PIPES = {"t2v": t2v_pipe, "i2v": i2v_pipe, "condition": condition_pipe}
        logger.info("LTX pipelines loaded (T2V + I2V + conditioning)")
        return _PIPES


def _free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _download_image(url: str, dest: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    with open(dest, "wb") as fh:
        fh.write(data)


def _prefetch_weights() -> None:
    """Startup prefetch (option c): download only the exact weight/config
    files the LTX pipes load, via hf_xet high-performance transfer when
    available (HF_XET_HIGH_PERFORMANCE=1 in the image). Runs in a daemon
    thread so /healthz answers immediately; from_pretrained then hits the
    warm HF cache instead of downloading mid-render."""
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            MODEL_ID,
            token=os.environ.get("HF_TOKEN"),
            allow_patterns=["transformer/diffusion_pytorch_model*-of-00008.safetensors", "transformer/diffusion_pytorch_model.safetensors.index.json", "text_encoder/*", "vae/*", "vocoder/*", "tokenizer/*", "*.json"],
        )
        logger.info("LTX weights prefetched to HF cache")
    except Exception as exc:
        logger.warning("weight prefetch failed (retries on first render): %s", exc)


@app.on_event("startup")
async def _startup_prefetch() -> None:
    threading.Thread(target=_prefetch_weights, daemon=True).start()


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "loaded": _PIPES is not None}


async def _render_impl(body: Dict[str, Any], x_worker_token: Optional[str] = Header(default=None)):
    expected = os.getenv("VAST_WORKER_TOKEN", "")
    if expected and not hmac.compare_digest(x_worker_token or "", expected):
        raise HTTPException(status_code=401, detail="invalid worker token")

    import numpy as np
    import soundfile as sf
    import torch
    from diffusers.utils import export_to_video, load_image

    try:
        from diffusers.pipelines.ltx2.pipeline_ltx2 import DISTILLED_SIGMA_VALUES
    except ImportError:  # diffusers >= 0.43 moved it to utils
        from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES

    prompt = body.get("prompt")
    if not prompt:
        raise HTTPException(status_code=422, detail="prompt is required")
    render_w = int(body.get("width") or RAW_W)
    render_h = int(body.get("height") or RAW_H)
    num_frames = int(body.get("num_frames") or 25)
    frame_rate = float(body.get("frame_rate") or FPS)
    quality = str(body.get("quality") or "standard").lower()
    max_frames = 65 if quality == "draft" else 121
    if quality == "draft":
        render_w = min(render_w, 768)
        render_h = min(render_h, 512)
    num_frames = min(num_frames, max_frames)
    num_frames = max(9, ((num_frames - 1) // 8) * 8 + 1)

    pipes = _load_pipes()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            def _img_from_url(url: str, name: str):
                path = os.path.join(tmpdir, name)
                _download_image(url, path)
                return load_image(path).resize((render_w, render_h))

            conditions = []
            conditioning = body.get("conditioning") or {}
            if isinstance(conditioning, dict) and conditioning.get("mode") in (
                "first_frame",
                "first_last_frame",
            ):
                from diffusers.pipelines.ltx2.pipeline_ltx2_condition import (
                    LTX2VideoCondition,
                )

                first_url = conditioning.get("first_image_url") or conditioning.get(
                    "first_frame_uri"
                )
                if first_url:
                    conditions.append(
                        LTX2VideoCondition(
                            _img_from_url(str(first_url), "cond_first.png"),
                            index=0,
                            strength=1.0,
                            crf=18,
                        )
                    )
                if conditioning.get("mode") == "first_last_frame":
                    last_url = conditioning.get("last_image_url") or conditioning.get(
                        "last_frame_uri"
                    )
                    if last_url:
                        conditions.append(
                            LTX2VideoCondition(
                                _img_from_url(str(last_url), "cond_last.png"),
                                index=max(0, num_frames - 1),
                                strength=1.0,
                                crf=18,
                            )
                        )

            init_image = None
            init_url = body.get("init_image_url") or body.get("init_image_r2_key")
            if init_url and not conditions:
                init_image = _img_from_url(str(init_url), "init.png")

            if conditions:
                active_pipe = pipes["condition"]
            elif init_image is not None:
                active_pipe = pipes["i2v"]
            else:
                active_pipe = pipes["t2v"]

            with torch.inference_mode():
                call_kwargs = dict(
                    prompt=prompt,
                    width=render_w,
                    height=render_h,
                    num_frames=num_frames,
                    frame_rate=frame_rate,
                    num_inference_steps=8,
                    sigmas=DISTILLED_SIGMA_VALUES,
                    guidance_scale=1.0,
                )
                if conditions:
                    output = active_pipe(conditions=conditions, **call_kwargs)
                elif init_image is not None:
                    output = active_pipe(image=init_image, image_crf=18, **call_kwargs)
                else:
                    output = active_pipe(**call_kwargs)

            raw_vid = os.path.join(tmpdir, "raw.mp4")
            raw_aud = os.path.join(tmpdir, "audio.wav")
            final_mp4 = os.path.join(tmpdir, "final.mp4")
            export_to_video(output.frames[0], raw_vid, fps=frame_rate)

            native_audio_ready = False
            if hasattr(output, "audio") and output.audio is not None:
                audio_np = np.squeeze(output.audio[0].float().cpu().numpy())
                if audio_np.ndim == 2 and audio_np.shape[0] <= 2:
                    audio_np = audio_np.T
                clip_duration = max((num_frames - 1) / frame_rate, 0.1)
                inferred_sr = int(round(audio_np.shape[0] / clip_duration)) if audio_np.size else 0
                sample_rate = inferred_sr if inferred_sr in (24000, 44100, 48000) else 48000
                sf.write(raw_aud, audio_np, samplerate=sample_rate)
                native_audio_ready = True

            scale_filter = (
                f"scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=decrease:flags=lanczos,"
                f"pad={TARGET_W}:{TARGET_H}:(ow-iw)/2:(oh-ih)/2,setsar=1"
            )
            if native_audio_ready:
                cmd = [
                    "ffmpeg", "-y", "-i", raw_vid, "-i", raw_aud,
                    "-vf", scale_filter,
                    "-af", "highpass=f=70,lowpass=f=11000,loudnorm=I=-18:TP=-2:LRA=8",
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", final_mp4,
                ]
            else:
                cmd = [
                    "ffmpeg", "-y", "-i", raw_vid,
                    "-vf", scale_filter,
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                    final_mp4,
                ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            with open(final_mp4, "rb") as fh:
                return Response(content=fh.read(), media_type="video/mp4")
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("vast worker render failed")
        raise HTTPException(status_code=500, detail=str(exc)[:300]) from exc
    finally:
        _free_cuda()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))


@app.post("/render")
async def render(body: Dict[str, Any], x_worker_token: Optional[str] = Header(default=None)):
    try:
        return await _render_impl(body, x_worker_token)
    except HTTPException:
        raise
    except Exception as exc:  # surface load/OOM errors instead of bare 500
        logger.exception("vast render failed")
        raise HTTPException(status_code=500,
                            detail=f"render failed: {type(exc).__name__}: {exc}"[:500])
