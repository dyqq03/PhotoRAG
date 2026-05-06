#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI entrypoint for the engineered PhotoRAG application."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from scripts.backend.api.analyze import router as analyze_router
from scripts.backend.api.feedback import router as feedback_router
from scripts.backend.api.history import router as history_router
from scripts.backend.api_schemas import HealthResponse
from scripts.backend.services.photorrag_service import PhotoRAGService
from scripts.backend.storage.sqlite_store import SQLiteStore


def create_app() -> FastAPI:
    app = FastAPI(
        title="PhotoRAG API",
        version="0.6.0",
        description="FastAPI backend for PhotoRAG text/image analysis, history and feedback.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    store = SQLiteStore()
    app.state.sqlite_store = store
    app.state.photorrag_service = PhotoRAGService(store=store)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "photorrag-api",
            "sqlite_path": str(store.db_path),
        }

    app.include_router(analyze_router)
    app.include_router(feedback_router)
    app.include_router(history_router)
    return app


app = create_app()
