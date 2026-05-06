#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pydantic models for the PhotoRAG HTTP boundary."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class TextAnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="用户的摄影场景、目标或问题。")


class AnalyzeResponse(BaseModel):
    session_id: str
    input_type: str
    result: dict[str, Any]


class FollowupRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户追问或补充信息。")
    session_id: str | None = Field(default=None, description="已保存的历史会话 ID。")
    previous_result: dict[str, Any] | None = Field(default=None, description="前端持有的上一轮完整结果。")
    followup_history: list[dict[str, Any]] = Field(default_factory=list)


class FollowupResponse(BaseModel):
    session_id: str
    followup: dict[str, Any]


class FeedbackRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    rating: int = Field(..., ge=1, le=5)
    comment: str = Field(default="", max_length=1000)


class FeedbackResponse(BaseModel):
    feedback_id: str
    session_id: str
    rating: int
    comment: str


class HistoryListResponse(BaseModel):
    items: list[dict[str, Any]]


class HistoryDetailResponse(BaseModel):
    session: dict[str, Any]
    followups: list[dict[str, Any]]
    feedback: list[dict[str, Any]]


class DeleteHistoryResponse(BaseModel):
    session_id: str
    deleted: bool


class HealthResponse(BaseModel):
    status: str
    service: str
    sqlite_path: str
