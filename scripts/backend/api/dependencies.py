#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI dependency helpers."""

from __future__ import annotations

from fastapi import Request

from scripts.backend.services.photorrag_service import PhotoRAGService
from scripts.backend.storage.sqlite_store import SQLiteStore


def get_service(request: Request) -> PhotoRAGService:
    return request.app.state.photorrag_service


def get_store(request: Request) -> SQLiteStore:
    return request.app.state.sqlite_store
