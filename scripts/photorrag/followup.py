#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Follow-up suggestions and incremental answers for PhotoRAG.

这个模块专门处理“追问”。设计目标是：

1. 首次回答后，只用确定性规则生成轻量追问建议，避免多花一次 LLM token。
2. 用户真的追问时，再调用一次 LLM，但只让模型输出增量更新。
3. 明显改变场景的追问交给 LangGraph 路由到“重新解析/检索”分支。
"""

from __future__ import annotations

import re
from typing import Any

from .config import PhotoRAGConfig
from .llm_client import OpenAICompatibleClient
from .prompts import FOLLOWUP_DELTA_SYSTEM, build_followup_delta_prompt
from .rule_engine import build_rule_prompt_context
from .schemas import FollowupResult, PipelineResult, RuleRecommendation, SceneAnalysis
from .utils import extract_json, normalize_list, truncate


DELTA_ONLY = "delta_only"
FULL_RERUN = "full_rerun"


class FollowupAssistant:
    def __init__(self, llm: OpenAICompatibleClient, config: PhotoRAGConfig) -> None:
        self.llm = llm
        self.config = config

    def suggest(self, result: PipelineResult) -> list[str]:
        """根据首次回答的缺失信息，生成 0 到 3 条追问建议。

        这里不调用 LLM。追问建议本质上是“缺什么问什么”，用规则生成更稳定，
        也能满足“不是每次都额外消耗 token”的目标。
        """

        scene = result.scene
        constraints = scene.constraints
        suggestions: list[str] = []

        if constraints.focal_length == "unknown" and constraints.lens == "unknown":
            suggestions.append("你使用的镜头焦距和最大光圈是多少？")
        elif "background_blur" in scene.desired_effect and "f/" not in constraints.lens.lower():
            suggestions.append("这支镜头最大光圈是多少？比如 f/1.8 还是 f/4。")

        if constraints.handheld == "unknown" and constraints.tripod == "unknown":
            suggestions.append("这次是手持拍摄，还是可以使用三脚架？")

        if scene.subject_motion == "unknown" and scene.subject in {"person", "portrait", "pet", "sports"}:
            suggestions.append("主体是静止摆拍，还是会走动/快速运动？")

        if result.exif_info is None:
            suggestions.append("你现在大概用的光圈、快门和 ISO 是多少？")
        elif not result.exif_info.has_exif:
            suggestions.append("如果方便，补充当前光圈、快门和 ISO，我可以只更新需要调整的部分。")

        if scene.lighting == "low_light":
            suggestions.append("你更优先要清晰度，还是更想压低噪点？")

        for missing in result.self_check.missing_parameters:
            cn_name = _parameter_hint(missing)
            if cn_name:
                suggestions.append(f"你希望我进一步细化{cn_name}设置吗？")

        return _dedupe_keep_order(suggestions, limit=3)

    def classify(self, followup_input: str, previous_result: PipelineResult) -> str:
        """判断追问是否需要重新走 RAG 检索。

        大多数追问只是补充焦距、光圈、当前参数或追问细节，走 ``delta_only``。
        只有当用户明显改变拍摄场景/主体/光线时，才走 ``full_rerun``。
        """

        text = followup_input.strip()
        if not text:
            return DELTA_ONLY

        change_markers = [
            "不是",
            "其实",
            "改成",
            "换成",
            "如果换",
            "如果是",
            "那如果",
            "场景变成",
            "重新",
        ]
        scene_tokens = [
            "风景",
            "宠物",
            "运动",
            "篮球",
            "足球",
            "演唱会",
            "室内",
            "户外",
            "白天",
            "夜景",
            "烟花",
            "星空",
            "车流",
            "光轨",
            "微距",
            "美食",
        ]
        if any(marker in text for marker in change_markers) and any(token in text for token in scene_tokens):
            return FULL_RERUN

        # 用户明确否定上一轮核心场景时，也进入完整检索分支。
        previous_scene = previous_result.scene.scene_type
        if previous_scene in {"night_portrait", "portrait"} and any(token in text for token in ["不是拍人", "不拍人像"]):
            return FULL_RERUN

        return DELTA_ONLY

    def answer(
        self,
        followup_input: str,
        previous_result: PipelineResult,
        followup_history: list[FollowupResult] | None = None,
        route: str = DELTA_ONLY,
        scene: SceneAnalysis | None = None,
        rule_recommendation: RuleRecommendation | None = None,
        evidence_context: str = "",
        evidence_ids: list[str] | None = None,
    ) -> FollowupResult:
        """调用 LLM 生成追问的增量回答。"""

        previous_summary = build_previous_summary(previous_result)
        history_summary = [
            {
                "question": item.question,
                "answer": truncate(item.answer, 240),
                "updated_parameters": [
                    {
                        "parameter": param.parameter,
                        "value": param.value,
                    }
                    for param in item.updated_parameters[:4]
                ],
            }
            for item in (followup_history or [])[-3:]
        ]
        new_context = {}
        if scene is not None:
            new_context["scene"] = scene.to_dict()
        if rule_recommendation is not None:
            new_context["rule_summary"] = build_rule_prompt_context(rule_recommendation)
        if evidence_context:
            new_context["evidence_context"] = truncate(evidence_context, 1800)
        if evidence_ids:
            new_context["evidence_ids"] = evidence_ids[:8]

        raw = self.llm.chat(
            messages=[
                {"role": "system", "content": FOLLOWUP_DELTA_SYSTEM},
                {
                    "role": "user",
                    "content": build_followup_delta_prompt(
                        followup_input=followup_input,
                        previous_summary=previous_summary,
                        followup_history=history_summary,
                        route=route,
                        new_context=new_context,
                    ),
                },
            ],
            temperature=self.config.temperature,
            max_tokens=900,
            force_json=True,
        )
        data = extract_json(raw)
        if not isinstance(data, dict):
            raise ValueError("追问回答输出不是 JSON 对象。")
        result = FollowupResult.from_dict(data, question=followup_input, raw_text=raw, route=route)
        if not result.answer:
            raise ValueError("追问回答缺少 answer 字段。")
        return result


def build_previous_summary(result: PipelineResult) -> dict[str, Any]:
    """把完整结果压缩成追问 prompt 可用的小摘要。"""

    return {
        "user_input": result.user_input,
        "input_mode": result.input_mode,
        "scene": result.scene.to_dict(),
        "recommended_parameters": [
            {
                "parameter": item.normalized_parameter,
                "display_name": item.parameter,
                "value": item.value,
                "reason": truncate(item.reason, 120),
                "risk": truncate(item.risk, 100),
            }
            for item in result.advice.recommended_parameters
        ],
        "priority": result.advice.priority[:5],
        "risks": result.advice.risks[:5],
        "assumptions": result.advice.assumptions[:5],
        "rule_summary": build_rule_prompt_context(result.rule_recommendation),
        "self_check": result.self_check.to_dict(),
        "evidence_ids": [item.id for item in result.evidences[:8]],
        "image_context": _image_summary(result),
    }


def _image_summary(result: PipelineResult) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    if result.exif_info is not None:
        summary["exif"] = result.exif_info.to_dict()
    if result.vision_analysis is not None:
        summary["vision_analysis"] = result.vision_analysis.to_dict()
    if result.image_diagnosis is not None:
        summary["image_diagnosis"] = result.image_diagnosis.to_dict()
    return summary


def _parameter_hint(parameter: str) -> str:
    return {
        "aperture": "光圈",
        "shutter_speed": "快门",
        "iso": "ISO",
        "white_balance": "白平衡",
        "focus": "对焦",
    }.get(parameter, "")


def _dedupe_keep_order(items: list[str], limit: int) -> list[str]:
    results: list[str] = []
    seen: set[str] = set()
    for item in normalize_list(items):
        normalized = re.sub(r"\s+", "", item)
        if normalized in seen:
            continue
        seen.add(normalized)
        results.append(item)
        if len(results) >= limit:
            break
    return results
