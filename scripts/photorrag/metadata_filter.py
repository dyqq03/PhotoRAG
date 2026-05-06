#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Metadata filtering policy for hybrid retrieval.

Metadata filter 容易“一刀切”误伤召回，尤其是本项目有 core/auxiliary 两层知识库：

1. core 知识通常 scene_type 更准确，适合更强的场景约束。
2. auxiliary 知识有很多通用相机知识，scene_type 可能是 general/unknown。
3. 用户问题的信息经常不完整，硬过滤过早会漏掉有用证据。

因此这里采用两层设计：
- soft：默认模式，不丢候选，只根据 metadata 匹配情况加减分。
- hard：可选模式，只对 scene_type / lighting / subject 这类标量字段做检索前过滤，
  并且保留 general/unknown 和兼容场景，减少漏召回。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .schemas import Evidence, QueryPlan, SceneAnalysis


UNKNOWN_VALUES = {"", "unknown", "general"}


SCENE_COMPATIBLE: dict[str, set[str]] = {
    "night_portrait": {"low_light_portrait", "portrait", "indoor_portrait"},
    "low_light_portrait": {"night_portrait", "portrait", "indoor_portrait"},
    "daytime_portrait": {"portrait", "outdoor_portrait", "backlit_scene"},
    "portrait": {"night_portrait", "low_light_portrait", "daytime_portrait", "indoor_portrait"},
    "sports": {"indoor_sports", "wildlife", "pet", "stage_performance"},
    "indoor_sports": {"sports", "live_performance", "stage_performance"},
    "pet": {"sports", "wildlife"},
    "wildlife": {"sports", "pet"},
    "landscape": {"night_scene", "moving_water", "sunrise_sunset", "architecture"},
    "night_scene": {"landscape", "fireworks", "traffic_trails", "astro"},
    "live_performance": {"stage_performance", "indoor_portrait", "low_light_portrait"},
    "stage_performance": {"live_performance", "indoor_portrait", "low_light_portrait"},
}


SCENE_CONFLICTS: dict[str, set[str]] = {
    "night_portrait": {"time_lapse", "moving_water", "fireworks", "traffic_trails", "astro"},
    "low_light_portrait": {"time_lapse", "moving_water", "fireworks", "traffic_trails", "astro"},
    "portrait": {"time_lapse", "moving_water", "fireworks", "traffic_trails", "astro"},
}


SLOW_SHUTTER_TERMS = ["光轨", "车流", "星轨", "延时", "长曝光", "B门", "30秒", "1秒 - 30秒"]


@dataclass(slots=True)
class MetadataFilterPolicy:
    scene_type: str = ""
    lighting: str = ""
    subject: str = ""
    parameter_types: set[str] = field(default_factory=set)
    effect_types: set[str] = field(default_factory=set)
    scene_candidates: set[str] = field(default_factory=set)
    avoid_scene_types: set[str] = field(default_factory=set)
    avoid_content_terms: list[str] = field(default_factory=list)

    def hard_allows(self, evidence: Evidence) -> bool:
        """Whether an evidence can pass optional hard metadata pre-filter."""

        if self.scene_candidates and evidence.scene_type:
            if evidence.scene_type not in self.scene_candidates and evidence.scene_type != "general":
                return False
        if self.lighting and self.lighting not in UNKNOWN_VALUES and evidence.lighting:
            if evidence.lighting not in {self.lighting, "unknown"}:
                return False
        if self.subject and self.subject not in UNKNOWN_VALUES and evidence.subject:
            if evidence.subject not in {self.subject, "general", "portrait"}:
                return False
        return True

    def score_adjustment(self, evidence: Evidence) -> float:
        """Soft metadata score adjustment used after dense/BM25 retrieval."""

        score = 0.0
        if self.scene_type and self.scene_type not in UNKNOWN_VALUES:
            if evidence.scene_type == self.scene_type:
                score += 0.16
            elif evidence.scene_type in SCENE_COMPATIBLE.get(self.scene_type, set()):
                score += 0.06
            elif evidence.scene_type in {"general", "unknown", ""}:
                score += 0.01
            else:
                score -= 0.03

        if self.lighting and self.lighting not in UNKNOWN_VALUES:
            if evidence.lighting == self.lighting:
                score += 0.03
            elif evidence.lighting not in {"", "unknown"}:
                score -= 0.01

        if self.subject and self.subject not in UNKNOWN_VALUES:
            if evidence.subject == self.subject:
                score += 0.03
            elif evidence.subject in {"general", "portrait"}:
                score += 0.01
            elif evidence.subject:
                score -= 0.01

        param_overlap = self.parameter_types.intersection(evidence.parameter_type)
        effect_overlap = self.effect_types.intersection(evidence.effect_type)
        score += min(0.08, 0.02 * len(param_overlap))
        score += min(0.06, 0.02 * len(effect_overlap))

        if self.parameter_types and evidence.parameter_type and not param_overlap:
            score -= 0.02
        if self.effect_types and evidence.effect_type and not effect_overlap:
            score -= 0.01

        if self.is_conflict(evidence):
            score -= 0.25
        return score

    def is_conflict(self, evidence: Evidence) -> bool:
        if evidence.scene_type in self.avoid_scene_types:
            return True
        if any(term in evidence.id for term in self.avoid_content_terms):
            return True
        return any(term in evidence.content for term in self.avoid_content_terms)

    def milvus_expr(self, library_tier: str, mode: str = "soft") -> str:
        """Build Milvus scalar expr.

        soft/off 模式只过滤 library_tier；hard 模式才增加安全 metadata 约束。
        注意这里不对 parameter_type/effect_type 做硬过滤，因为它们在当前 schema
        中是数组/文本派生字段，过早过滤很容易漏掉辅助知识。
        """

        parts = [f'library_tier == "{_escape(library_tier)}"']
        if mode != "hard":
            return " and ".join(parts)

        scene_values = _hard_values(self.scene_candidates, include_general=True)
        if scene_values:
            parts.append(_in_expr("scene_type", scene_values))

        if self.lighting and self.lighting not in UNKNOWN_VALUES:
            parts.append(_in_expr("lighting", [self.lighting, "unknown"]))

        if self.subject and self.subject not in UNKNOWN_VALUES:
            parts.append(_in_expr("subject", [self.subject, "general", "portrait"]))

        return " and ".join(parts)


def build_metadata_filter(query_plan: QueryPlan, scene: SceneAnalysis | None = None) -> MetadataFilterPolicy:
    filters = query_plan.filters
    scene_type = filters.get("scene_type") or (scene.scene_type if scene else "")
    lighting = filters.get("lighting") or (scene.lighting if scene else "")
    subject = filters.get("subject") or (scene.subject if scene else "")
    parameter_types = set(filters.get("parameter_type") or [])
    effect_types = set(filters.get("effect_type") or (scene.desired_effect if scene else []))

    scene_candidates: set[str] = set()
    if scene_type and scene_type not in UNKNOWN_VALUES:
        scene_candidates.add(scene_type)
        scene_candidates.update(SCENE_COMPATIBLE.get(scene_type, set()))

    avoid_scene_types = set(SCENE_CONFLICTS.get(scene_type, set()))
    avoid_terms: list[str] = []
    if scene is not None:
        if scene.scene_type in {"night_portrait", "low_light_portrait", "portrait"}:
            if "motion_blur" not in scene.desired_effect and scene.constraints.tripod is not True:
                avoid_terms = SLOW_SHUTTER_TERMS

    return MetadataFilterPolicy(
        scene_type=scene_type,
        lighting=lighting,
        subject=subject,
        parameter_types=parameter_types,
        effect_types=effect_types,
        scene_candidates=scene_candidates,
        avoid_scene_types=avoid_scene_types,
        avoid_content_terms=avoid_terms,
    )


def _hard_values(values: set[str], include_general: bool = False) -> list[str]:
    cleaned = sorted(value for value in values if value and value != "unknown")
    if include_general:
        cleaned.extend(["general", "unknown"])
    return list(dict.fromkeys(cleaned))


def _in_expr(field: str, values: list[str]) -> str:
    quoted = ", ".join(f'"{_escape(value)}"' for value in values)
    return f"{field} in [{quoted}]"


def _escape(value: Any) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"')
