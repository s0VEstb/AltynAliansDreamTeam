"""FastAPI application entrypoint serving /api and compiled frontend static assets."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import backend.ml  # noqa: F401  # Initialize OpenMP thread limits & LightGBM before FastAPI workers
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api.routes import router
from backend.config import ROOT_DIR, get_settings
from backend.db import init_db
from backend.ml.inference import Level1Scorer


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    db_path = init_db(bootstrap_from_snapshot=True)
    app.state.db_path = db_path
    try:
        app.state.scorer = Level1Scorer()
    except FileNotFoundError:
        app.state.scorer = None
    yield


app = FastAPI(
    title="Альянс Алтын: Индекс влияния внешней среды",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

STATIC_DIR: Path = ROOT_DIR / "backend" / "static"
if STATIC_DIR.exists() and (STATIC_DIR / "index.html").exists():
    assets_dir = STATIC_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="static-assets")
    fonts_dir = STATIC_DIR / "fonts"
    if fonts_dir.exists():
        app.mount("/fonts", StaticFiles(directory=str(fonts_dir)), name="static-fonts")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="Not Found")
        candidate = (STATIC_DIR / full_path).resolve()
        if full_path and candidate.is_file() and STATIC_DIR.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(STATIC_DIR / "index.html")
