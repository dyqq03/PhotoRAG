#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analysis and followup routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from scripts.backend.api.dependencies import get_service
from scripts.backend.api_schemas import (
    AnalyzeResponse,
    FollowupRequest,
    FollowupResponse,
    TextAnalyzeRequest,
)
from scripts.backend.services.photorrag_service import PhotoRAGService


router = APIRouter(prefix="/api", tags=["analysis"])


@router.post("/analyze/text", response_model=AnalyzeResponse)
def analyze_text(
    payload: TextAnalyzeRequest,
    service: PhotoRAGService = Depends(get_service),
) -> dict:
    try:
        return service.analyze_text(payload.text.strip())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


@router.post("/analyze/image", response_model=AnalyzeResponse)
def analyze_image(
    user_goal: str = Form(default=""),
    image: UploadFile = File(...),
    service: PhotoRAGService = Depends(get_service),
) -> dict:
    try:
        return service.analyze_image(user_goal.strip(), image)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


@router.post("/followup", response_model=FollowupResponse)
def followup(
    payload: FollowupRequest,
    service: PhotoRAGService = Depends(get_service),
) -> dict:
    try:
        return service.run_followup(
            question=payload.question.strip(),
            session_id=payload.session_id,
            previous_result=payload.previous_result,
            followup_history=payload.followup_history,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
