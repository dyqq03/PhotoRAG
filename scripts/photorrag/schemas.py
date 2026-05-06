#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataclasses and lightweight validators for PhotoRAG."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .constants import (
    EFFECT_ALIASES,
    LIGHTING_ALIASES,
    PARAMETER_ALIASES,
    PARAMETER_CN_NAMES,
    SCENE_ALIASES,
    SUBJECT_ALIASES,
    VALID_PARAMETER_TYPES,
)
from .utils import normalize_bool, normalize_list, normalize_str


@dataclass(slots=True)
class UserConstraints:
    handheld: bool | str = "unknown"
    tripod: bool | str = "unknown"
    flash: bool | str = "unknown"
    camera_model: str = "unknown"
    lens: str = "unknown"
    focal_length: str = "unknown"

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "UserConstraints":
        data = data or {}
        return cls(
            handheld=normalize_bool(data.get("handheld"), "unknown"),
            tripod=normalize_bool(data.get("tripod"), "unknown"),
            flash=normalize_bool(data.get("flash"), "unknown"),
            camera_model=normalize_str(data.get("camera_model"), "unknown"),
            lens=normalize_str(data.get("lens"), "unknown"),
            focal_length=normalize_str(data.get("focal_length"), "unknown"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SceneAnalysis:
    scene_type: str = "general"
    lighting: str = "unknown"
    subject: str = "general"
    subject_motion: str = "unknown"
    desired_effect: list[str] = field(default_factory=list)
    constraints: UserConstraints = field(default_factory=UserConstraints)
    problem: str = "unknown"
    raw_user_intent: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, raw_user_intent: str = "") -> "SceneAnalysis":
        data = data or {}
        lighting = _normalize_lighting(data.get("lighting"))
        subject = _normalize_subject(data.get("subject"))
        desired_effect = _normalize_effects(data.get("desired_effect"))
        scene_type = _normalize_scene_type(
            data.get("scene_type"),
            lighting=lighting,
            subject=subject,
            desired_effect=desired_effect,
            raw_user_intent=raw_user_intent,
        )
        return cls(
            scene_type=scene_type,
            lighting=lighting,
            subject=subject,
            subject_motion=normalize_str(data.get("subject_motion"), "unknown"),
            desired_effect=desired_effect,
            constraints=UserConstraints.from_dict(data.get("constraints")),
            problem=normalize_str(data.get("problem"), "unknown"),
            raw_user_intent=raw_user_intent,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _slug(value: Any, default: str = "unknown") -> str:
    return normalize_str(value, default).strip().lower().replace("-", "_").replace(" ", "_")


def _normalize_lighting(value: Any) -> str:
    text = _slug(value, "unknown")
    return LIGHTING_ALIASES.get(text, text)


def _normalize_subject(value: Any) -> str:
    text = _slug(value, "general")
    return SUBJECT_ALIASES.get(text, text)


def _normalize_effects(value: Any) -> list[str]:
    effects: list[str] = []
    seen: set[str] = set()
    for item in normalize_list(value):
        text = _slug(item, "")
        mapped = EFFECT_ALIASES.get(text, text)
        if not mapped or mapped in seen:
            continue
        seen.add(mapped)
        effects.append(mapped)
    return effects


def _normalize_scene_type(
    value: Any,
    lighting: str,
    subject: str,
    desired_effect: list[str],
    raw_user_intent: str,
) -> str:
    text = _slug(value, "general")
    scene_type = SCENE_ALIASES.get(text, text)
    raw = raw_user_intent or ""
    is_person = subject in {"person", "portrait"} or any(word in raw for word in ["人像", "拍人", "人物", "肖像"])
    is_night = lighting == "low_light" or any(word in raw for word in ["晚上", "夜景", "夜晚", "霓虹", "暗光", "弱光"])

    if scene_type in {"street", "portrait", "general"} and is_person and is_night:
        return "night_portrait"
    if scene_type == "low_light" and is_person:
        return "low_light_portrait"
    if scene_type == "night_scene" and is_person:
        return "night_portrait"
    if scene_type == "portrait" and "background_blur" in desired_effect and is_night:
        return "night_portrait"
    return scene_type


@dataclass(slots=True)
class QueryPlan:
    queries: list[str] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "QueryPlan":
        data = data or {}
        queries = normalize_list(data.get("queries"))
        filters = data.get("filters")
        if not isinstance(filters, dict):
            filters = {}
        parameter_type = [
            item for item in normalize_list(filters.get("parameter_type")) if item in VALID_PARAMETER_TYPES
        ]
        filters = {
            "scene_type": normalize_str(filters.get("scene_type"), ""),
            "lighting": normalize_str(filters.get("lighting"), ""),
            "subject": normalize_str(filters.get("subject"), ""),
            "effect_type": normalize_list(filters.get("effect_type")),
            "parameter_type": parameter_type,
        }
        return cls(
            queries=queries,
            filters={k: v for k, v in filters.items() if not _is_empty_filter_value(v)},
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ExifInfo:
    camera_model: str = "unknown"
    lens_model: str = "unknown"
    focal_length: str = "unknown"
    focal_length_35mm: str = "unknown"
    aperture: str = "unknown"
    shutter_speed: str = "unknown"
    iso: int | str = "unknown"
    exposure_compensation: str = "unknown"
    white_balance: str = "unknown"
    flash: str = "unknown"
    metering_mode: str = "unknown"
    datetime_original: str = "unknown"
    image_width: int | str = "unknown"
    image_height: int | str = "unknown"
    has_exif: bool = False
    missing_fields: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ExifInfo":
        data = data or {}
        iso = data.get("iso", "unknown")
        if isinstance(iso, str) and iso.isdigit():
            iso = int(iso)
        return cls(
            camera_model=normalize_str(data.get("camera_model"), "unknown"),
            lens_model=normalize_str(data.get("lens_model"), "unknown"),
            focal_length=normalize_str(data.get("focal_length"), "unknown"),
            focal_length_35mm=normalize_str(data.get("focal_length_35mm"), "unknown"),
            aperture=normalize_str(data.get("aperture"), "unknown"),
            shutter_speed=normalize_str(data.get("shutter_speed"), "unknown"),
            iso=iso if iso not in {None, ""} else "unknown",
            exposure_compensation=normalize_str(data.get("exposure_compensation"), "unknown"),
            white_balance=normalize_str(data.get("white_balance"), "unknown"),
            flash=normalize_str(data.get("flash"), "unknown"),
            metering_mode=normalize_str(data.get("metering_mode"), "unknown"),
            datetime_original=normalize_str(data.get("datetime_original"), "unknown"),
            image_width=data.get("image_width", "unknown") or "unknown",
            image_height=data.get("image_height", "unknown") or "unknown",
            has_exif=bool(data.get("has_exif", False)),
            missing_fields=normalize_list(data.get("missing_fields")),
            warnings=normalize_list(data.get("warnings")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class VisionAnalysis:
    scene_type: str = "general"
    lighting: str = "unknown"
    subject: str = "general"
    subject_motion: str = "unknown"
    image_quality_issue: list[str] = field(default_factory=list)
    inferred_effect: list[str] = field(default_factory=list)
    background: str = "unknown"
    exposure_quality: str = "unknown"
    color_cast: str = "unknown"
    blur_reason: str = "unknown"
    confidence: float = 0.0
    enabled: bool = True
    error: str = ""
    raw_text: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, raw_text: str = "") -> "VisionAnalysis":
        data = data or {}
        confidence = data.get("confidence", 0.0)
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.0
        return cls(
            scene_type=_normalize_scene_type(
                data.get("scene_type"),
                lighting=_normalize_lighting(data.get("lighting")),
                subject=_normalize_subject(data.get("subject")),
                desired_effect=_normalize_effects(data.get("inferred_effect") or data.get("desired_effect")),
                raw_user_intent=raw_text,
            ),
            lighting=_normalize_lighting(data.get("lighting")),
            subject=_normalize_subject(data.get("subject")),
            subject_motion=normalize_str(data.get("subject_motion"), "unknown"),
            image_quality_issue=_normalize_slug_list(data.get("image_quality_issue")),
            inferred_effect=_normalize_effects(data.get("inferred_effect") or data.get("desired_effect")),
            background=normalize_str(data.get("background"), "unknown"),
            exposure_quality=normalize_str(data.get("exposure_quality"), "unknown"),
            color_cast=normalize_str(data.get("color_cast"), "unknown"),
            blur_reason=normalize_str(data.get("blur_reason"), "unknown"),
            confidence=max(0.0, min(1.0, confidence)),
            enabled=bool(data.get("enabled", True)),
            error=normalize_str(data.get("error"), ""),
            raw_text=raw_text,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ImageDiagnosis:
    issues: list[str] = field(default_factory=list)
    current_parameters: dict[str, str] = field(default_factory=dict)
    parameter_mismatches: list[str] = field(default_factory=list)
    suggested_fixes: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    severity: str = "low"
    has_current_parameters: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Evidence:
    id: str
    content: str
    score: float = 0.0
    final_score: float = 0.0
    matched_query: str = ""
    category: str = ""
    scene_type: str = ""
    subject: str = ""
    subject_motion: str = ""
    lighting: str = ""
    parameter_type: list[str] = field(default_factory=list)
    effect_type: list[str] = field(default_factory=list)
    library_tier: str = ""
    source_name: str = ""
    source_level: str = ""
    source_urls: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_entity(
        cls,
        entity: Any,
        score: float,
        matched_query: str,
        final_score: float | None = None,
    ) -> "Evidence":
        def get(name: str, default: Any = "") -> Any:
            try:
                return entity.get(name, default)
            except AttributeError:
                return getattr(entity, name, default)

        return cls(
            id=normalize_str(get("id"), ""),
            content=normalize_str(get("content"), ""),
            score=float(score),
            final_score=float(final_score if final_score is not None else score),
            matched_query=matched_query,
            category=normalize_str(get("category"), ""),
            scene_type=normalize_str(get("scene_type"), ""),
            subject=normalize_str(get("subject"), ""),
            subject_motion=normalize_str(get("subject_motion"), ""),
            lighting=normalize_str(get("lighting"), ""),
            parameter_type=normalize_list(get("parameter_type")),
            effect_type=normalize_list(get("effect_type")),
            library_tier=normalize_str(get("library_tier"), ""),
            source_name=normalize_str(get("source_name"), ""),
            source_level=normalize_str(get("source_level"), ""),
            source_urls=normalize_list(get("source_urls")),
            metadata=get("metadata") if isinstance(get("metadata"), dict) else {},
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ParameterRecommendation:
    parameter: str
    value: str
    reason: str
    risk: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParameterRecommendation":
        parameter = normalize_str(data.get("parameter") or data.get("name"), "")
        value = normalize_str(data.get("value") or data.get("recommendation"), "")
        reason = normalize_str(data.get("reason") or data.get("why"), "")
        risk = normalize_str(data.get("risk"), "")
        return cls(parameter=parameter, value=value, reason=reason, risk=risk)

    @property
    def normalized_parameter(self) -> str:
        text = self.parameter.strip().lower()
        if text in PARAMETER_ALIASES:
            return PARAMETER_ALIASES[text]
        for alias, canonical in PARAMETER_ALIASES.items():
            if alias.lower() in text:
                return canonical
        for canonical, cn_name in PARAMETER_CN_NAMES.items():
            if cn_name in self.parameter or canonical == text:
                return canonical
        return text

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ParameterAdvice:
    scene_judgement: str = ""
    assumptions: list[str] = field(default_factory=list)
    recommended_parameters: list[ParameterRecommendation] = field(default_factory=list)
    priority: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    knowledge_base_logic: list[str] = field(default_factory=list)
    model_supplements: list[str] = field(default_factory=list)
    raw_text: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, raw_text: str = "") -> "ParameterAdvice":
        data = data or {}
        raw_recommendations = data.get("recommended_parameters") or data.get("parameters") or []
        recommendations: list[ParameterRecommendation] = []
        if isinstance(raw_recommendations, dict):
            raw_recommendations = [
                {"parameter": key, "value": value, "reason": ""}
                for key, value in raw_recommendations.items()
            ]
        if isinstance(raw_recommendations, list):
            for item in raw_recommendations:
                if isinstance(item, dict):
                    recommendations.append(ParameterRecommendation.from_dict(item))

        return cls(
            scene_judgement=normalize_str(data.get("scene_judgement") or data.get("scene"), ""),
            assumptions=normalize_list(data.get("assumptions")),
            recommended_parameters=recommendations,
            priority=normalize_list(data.get("priority")),
            risks=normalize_list(data.get("risks")),
            alternatives=normalize_list(data.get("alternatives")),
            evidence_ids=normalize_list(data.get("evidence_ids")),
            knowledge_base_logic=normalize_list(
                data.get("knowledge_base_logic")
                or data.get("evidence_supported_logic")
                or data.get("from_knowledge_base")
            ),
            model_supplements=normalize_list(
                data.get("model_supplements")
                or data.get("llm_supplements")
                or data.get("model_generated_content")
            ),
            raw_text=raw_text,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RuleRecommendation:
    recommended_range: dict[str, str] = field(default_factory=dict)
    hard_constraints: dict[str, str] = field(default_factory=dict)
    soft_preferences: dict[str, str] = field(default_factory=dict)
    priority: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    diagnosis: list[str] = field(default_factory=list)
    applied_rules: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    numeric_limits: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SelfCheckResult:
    passed: bool
    warnings: list[str] = field(default_factory=list)
    missing_parameters: list[str] = field(default_factory=list)
    evidence_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class FollowupResult:
    """追问的轻量增量回答。

    追问不应该重复输出完整 RAG 报告，所以这里单独定义一个比
    ``PipelineResult`` 更小的返回对象。前端只展示 ``answer`` 和确实变化的参数。
    """

    question: str
    answer: str
    updated_parameters: list[ParameterRecommendation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    needs_full_rerun: bool = False
    route: str = "delta_only"
    raw_text: str = ""

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any] | None,
        question: str,
        raw_text: str = "",
        route: str = "delta_only",
    ) -> "FollowupResult":
        data = data or {}
        raw_parameters = data.get("updated_parameters") or data.get("parameters") or []
        updated_parameters: list[ParameterRecommendation] = []
        if isinstance(raw_parameters, dict):
            raw_parameters = [
                {"parameter": key, "value": value, "reason": ""}
                for key, value in raw_parameters.items()
            ]
        if isinstance(raw_parameters, list):
            for item in raw_parameters:
                if isinstance(item, dict):
                    updated_parameters.append(ParameterRecommendation.from_dict(item))

        return cls(
            question=question,
            answer=normalize_str(data.get("answer") or data.get("delta_answer"), ""),
            updated_parameters=updated_parameters,
            warnings=normalize_list(data.get("warnings")),
            assumptions=normalize_list(data.get("assumptions")),
            references=normalize_list(data.get("references") or data.get("evidence_ids")),
            needs_full_rerun=bool(data.get("needs_full_rerun", route == "full_rerun")),
            route=normalize_str(data.get("route"), route),
            raw_text=raw_text,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PipelineResult:
    user_input: str
    scene: SceneAnalysis
    query_plan: QueryPlan
    evidences: list[Evidence]
    evidence_context: str
    rule_recommendation: RuleRecommendation
    advice: ParameterAdvice
    self_check: SelfCheckResult
    final_markdown: str
    exif_info: ExifInfo | None = None
    vision_analysis: VisionAnalysis | None = None
    image_diagnosis: ImageDiagnosis | None = None
    input_mode: str = "text"
    image_path: str = ""
    followup_suggestions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "user_input": self.user_input,
            "scene": self.scene.to_dict(),
            "query_plan": self.query_plan.to_dict(),
            "evidences": [item.to_dict() for item in self.evidences],
            "evidence_context": self.evidence_context,
            "rule_recommendation": self.rule_recommendation.to_dict(),
            "advice": self.advice.to_dict(),
            "self_check": self.self_check.to_dict(),
            "final_markdown": self.final_markdown,
            "input_mode": self.input_mode,
            "image_path": self.image_path,
            "followup_suggestions": self.followup_suggestions,
        }
        if self.exif_info is not None:
            data["exif_info"] = self.exif_info.to_dict()
        if self.vision_analysis is not None:
            data["vision_analysis"] = self.vision_analysis.to_dict()
        if self.image_diagnosis is not None:
            data["image_diagnosis"] = self.image_diagnosis.to_dict()
        return data


def _normalize_slug_list(value: Any) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()
    for item in normalize_list(value):
        text = _slug(item, "")
        if not text or text in seen:
            continue
        seen.add(text)
        items.append(text)
    return items


def _is_empty_filter_value(value: Any) -> bool:
    """判断 QueryPlan filter 字段是否为空。

    这里不能写成 ``value in {"", []}``：list 是不可哈希对象，放进 set 会触发
    ``TypeError: unhashable type: 'list'``。当启发式兜底关闭时，这类解析错误会
    直接暴露到前端，所以用显式判断更稳。
    """

    return value == "" or value == []
