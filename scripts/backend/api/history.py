#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""History routes backed by local SQLite."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from scripts.backend.api.dependencies import get_store
from scripts.backend.api_schemas import DeleteHistoryResponse, HistoryDetailResponse, HistoryListResponse
from scripts.backend.storage.sqlite_store import SQLiteStore


router = APIRouter(prefix="/api/history", tags=["history"])


@router.get("", response_model=HistoryListResponse)
def list_history(
    limit: int = Query(default=30, ge=1, le=100),
    store: SQLiteStore = Depends(get_store),
) -> dict:
    return {"items": store.list_sessions(limit=limit)}


@router.get("/{session_id}", response_model=HistoryDetailResponse)
def get_history_detail(
    session_id: str,
    store: SQLiteStore = Depends(get_store),
) -> dict:
    detail = store.session_detail(session_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"session_id 不存在：{session_id}")
    return detail


@router.delete("/{session_id}", response_model=DeleteHistoryResponse)
def delete_history(
    session_id: str,
    store: SQLiteStore = Depends(get_store),
) -> dict:
    deleted = store.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"session_id 不存在：{session_id}")
    return {"session_id": session_id, "deleted": True}
