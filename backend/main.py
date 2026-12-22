from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import FRONTEND_DIST_DIR
from backend.model import ModelState, load_model_state
from backend.pipeline import (
    ValidationError,
    run_batch_prediction,
    run_single_prediction,
    validate_batch_size,
    validate_upload,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model_state()
    yield


app = FastAPI(title="Flower Species Identifier", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_model_state() -> ModelState:
    state: ModelState | None = getattr(app.state, "model", None)
    if state is None:
        state = load_model_state()
        app.state.model = state
    return state


def _require_loaded_model() -> ModelState:
    state = _get_model_state()
    if not state.loaded:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts not loaded. Train the model and place model.pt in ml/artifacts/.",
        )
    return state


@app.get("/api/health")
def health() -> dict:
    state = _get_model_state()
    return {
        "loaded": state.loaded,
        "status": "ready" if state.loaded else "model_unloaded",
        "backbone": state.backbone,
        "device": state.device,
        "temperature": state.temperature,
        "confidence_threshold": state.confidence_threshold,
        "num_classes": len(state.class_names),
    }


@app.get("/api/classes")
def classes() -> dict:
    state = _get_model_state()
    return {
        "count": len(state.class_names),
        "classes": state.class_names,
    }


@app.post("/api/predict")
async def predict_single(file: UploadFile = File(...)) -> dict:
    state = _require_loaded_model()
    raw_bytes = await file.read()
    filename = file.filename or "image"
    try:
        validate_upload(filename, file.content_type, raw_bytes)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return run_single_prediction(filename, raw_bytes, state)


@app.post("/api/predict/batch")
async def predict_batch(
    files: list[UploadFile] = File(...),
    mode: Literal["parallel", "sequential"] = Query("parallel"),
) -> dict:
    state = _require_loaded_model()
    try:
        validate_batch_size(len(files))
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    items: list[tuple[str, bytes]] = []
    for upload in files:
        raw_bytes = await upload.read()
        filename = upload.filename or "image"
        try:
            validate_upload(filename, upload.content_type, raw_bytes)
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        items.append((filename, raw_bytes))

    return run_batch_prediction(items, mode, state)


if FRONTEND_DIST_DIR.exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_frontend(full_path: str):
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="Not found")
        candidate = FRONTEND_DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST_DIR / "index.html")
