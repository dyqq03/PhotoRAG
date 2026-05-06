#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""User feedback route."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from scripts.backend.api.dependencies import get_store
from scripts.backend.api_schemas import FeedbackRequest, FeedbackResponse
from scripts.backend.storage.sqlite_store import SQLiteStore


router = APIRouter(prefix="/api", tags=["feedback"])


@router.post("/feedback", response_model=FeedbackResponse)
def create_feedback(
    payload: FeedbackRequest,
    store: SQLiteStore = Depends(get_store),
) -> dict:
    try:
        feedback_id = store.save_feedback(
            session_id=payload.session_id,
            rating=payload.rating,
            comment=payload.comment.strip(),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "feedback_id": feedback_id,
        "session_id": payload.session_id,
        "rating": payload.rating,
        "comment": payload.comment.strip(),
    }
