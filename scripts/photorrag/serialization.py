#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""JSON/dataclass adapters for API, history storage and frontend replay."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

from .schemas import (
    Evidence,
    ExifInfo,
    FollowupResult,
    ImageDiagnosis,
    ParameterAdvice,
    PipelineResult,
    QueryPlan,
    RuleRecommendation,
    SceneAnalysis,
    SelfCheckResult,
    VisionAnalysis,
)


def pipeline_result_from_dict(data: dict[str, Any]) -> PipelineResult:
    """Rebuild a ``PipelineResult`` from ``PipelineResult.to_dict()`` output.

    The core pipeline intentionally uses lightweight dataclasses. API responses
    and SQLite history store plain JSON, so this adapter keeps conversion logic
    in one place instead of leaking it into FastAPI routes or Streamlit views.
    """

    scene = SceneAnalysis.from_dict(data.get("scene"), raw_user_intent=data.get("user_input", ""))
    query_plan = QueryPlan.from_dict(data.get("query_plan"))
    evidences = [evidence_from_dict(item) for item in data.get("evidences") or []]
    rule_recommendation = _dataclass_from_dict(RuleRecommendation, data.get("rule_recommendation") or {})
    advice = ParameterAdvice.from_dict(
        data.get("advice"),
        raw_text=(data.get("advice") or {}).get("raw_text", ""),
    )
    self_check = self_check_from_dict(data.get("self_check") or {})

    return PipelineResult(
        user_input=str(data.get("user_input") or ""),
        scene=scene,
        query_plan=query_plan,
        evidences=evidences,
        evidence_context=str(data.get("evidence_context") or ""),
        rule_recommendation=rule_recommendation,
        advice=advice,
        self_check=self_check,
        final_markdown=str(data.get("final_markdown") or ""),
        exif_info=ExifInfo.from_dict(data.get("exif_info")) if data.get("exif_info") else None,
        vision_analysis=VisionAnalysis.from_dict(data.get("vision_analysis")) if data.get("vision_analysis") else None,
        image_diagnosis=_dataclass_from_dict(ImageDiagnosis, data.get("image_diagnosis") or {})
        if data.get("image_diagnosis")
        else None,
        input_mode=str(data.get("input_mode") or "text"),
        image_path=str(data.get("image_path") or ""),
        followup_suggestions=list(data.get("followup_suggestions") or []),
    )


def evidence_from_dict(data: dict[str, Any]) -> Evidence:
    return Evidence(
        id=str(data.get("id") or ""),
        content=str(data.get("content") or ""),
        score=float(data.get("score") or 0.0),
        final_score=float(data.get("final_score") or 0.0),
        matched_query=str(data.get("matched_query") or ""),
        category=str(data.get("category") or ""),
        scene_type=str(data.get("scene_type") or ""),
        subject=str(data.get("subject") or ""),
        subject_motion=str(data.get("subject_motion") or ""),
        lighting=str(data.get("lighting") or ""),
        parameter_type=list(data.get("parameter_type") or []),
        effect_type=list(data.get("effect_type") or []),
        library_tier=str(data.get("library_tier") or ""),
        source_name=str(data.get("source_name") or ""),
        source_level=str(data.get("source_level") or ""),
        source_urls=list(data.get("source_urls") or []),
        metadata=dict(data.get("metadata") or {}),
    )


def self_check_from_dict(data: dict[str, Any]) -> SelfCheckResult:
    return SelfCheckResult(
        passed=bool(data.get("passed", False)),
        warnings=list(data.get("warnings") or []),
        missing_parameters=list(data.get("missing_parameters") or []),
        evidence_warnings=list(data.get("evidence_warnings") or []),
    )


def followup_result_from_dict(data: dict[str, Any]) -> FollowupResult:
    return FollowupResult.from_dict(
        data,
        question=str(data.get("question") or ""),
        raw_text=str(data.get("raw_text") or ""),
        route=str(data.get("route") or "delta_only"),
    )


def _dataclass_from_dict(cls: type, data: dict[str, Any]) -> Any:
    allowed = {field.name for field in fields(cls)}
    return cls(**{key: value for key, value in data.items() if key in allowed})
