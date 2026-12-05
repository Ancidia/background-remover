"""Run locally with python -m uvicorn backend.main:app."""

from contextlib import asynccontextmanager
from io import BytesIO
import logging
import os
from pathlib import Path
from pickle import UnpicklingError
from threading import Lock
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, UploadFile, Form
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
import torch

from bgremove.imaging import MAX_BYTES, apply_alpha, read_upload
from bgremove.model import load_model, predict_mask, resolve_device

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "frontend" / "dist"
RESOLUTIONS = (192, 256, 320, 384, 512)
MODEL_ERROR = "Model could not be loaded. Check the backend log and BG_MODEL_PATH."
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    app.state.model = None
    app.state.inference_lock = Lock()
    path = Path(os.environ.get("BG_MODEL_PATH", ROOT / "weights" / "u2netp.pth"))
    try:
        device = resolve_device(os.getenv("BG_DEVICE", "auto"))
        if device.type == "cpu":
            torch.set_num_threads(int(os.getenv("BG_CPU_THREADS", "4")))
        model, architecture = load_model(path, os.getenv("BG_MODEL_ARCH"), device)
        app.state.model = model.eval()
        app.state.device = device
        app.state.architecture = architecture
        app.state.checkpoint = path.name
    except (OSError, RuntimeError, KeyError, ValueError, TypeError, EOFError, UnpicklingError):
        logger.exception("Could not load checkpoint %s", path)
    yield


app = FastAPI(title="Background Remover API", lifespan=lifespan)

@app.get("/api/health")
def health():
    if app.state.model is None:
        return {"ready": False, "detail": MODEL_ERROR}
    return {
        "ready": True,
        "architecture": app.state.architecture,
        "checkpoint": app.state.checkpoint,
        "device": app.state.device.type,
    }

def render_png(data, resolution, threshold):
    image = read_upload(data)
    with app.state.inference_lock:
        mask = predict_mask(app.state.model, image, resolution, app.state.device)
    output = BytesIO()
    apply_alpha(image, mask, threshold).save(output, format="PNG")
    return output.getvalue()


@app.post("/api/remove-background", response_class=Response, responses={200: {"content": {"image/png": {}}}})
def remove_background(
    file: UploadFile = File(...),
    resolution: int = Form(320),
    threshold: float | None = Form(None, ge=0, le=1),
):
    if resolution not in RESOLUTIONS:
        raise HTTPException(422, detail=f"Resolution must be one of {RESOLUTIONS}.")
    if app.state.model is None:
        raise HTTPException(503, detail=MODEL_ERROR)
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, detail="Image file must be 15 MB or smaller.")
    try:
        output = render_png(data, resolution, threshold)
    except ValueError as exc:
        raise HTTPException(415, detail=str(exc)) from exc

    original_name = (file.filename or "image").replace("\\", "/").split("/")[-1]
    stem = Path(original_name).stem or "image"
    name = quote(f"{stem[:100]}-cutout.png", safe="")
    return Response(
        output, media_type="image/png",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}", "Cache-Control": "no-store"},
    )


if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
