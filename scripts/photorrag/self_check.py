#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lightweight answer validation for parameter advice."""

from __future__ import annotations

import re

from .constants import PARAMETER_CN_NAMES
from .parameter_parser import parse_aperture_numbers, slowest_shutter_seconds
from .schemas import Evidence, ParameterAdvice, RuleRecommendation, SceneAnalysis, SelfCheckResult


MODEL_ONLY_NOTE = "由大模型生成，无证据样例检查"


class AnswerSelfChecker:
    def check(
        self,
        advice: ParameterAdvice,
        scene: SceneAnalysis,
        evidences: list[Evidence],
        rule_recommendation: RuleRecommendation | None = None,
    ) -> SelfCheckResult:
        warnings: list[str] = []
        evidence_warnings: list[str] = []
        is_model_only = any(MODEL_ONLY_NOTE in item for item in advice.assumptions)

        if not advice.recommended_parameters:
            warnings.append("未生成可靠参数建议，系统已停止输出参数表。")
            return SelfCheckResult(
                passed=False,
                warnings=warnings,
                missing_parameters=[],
                evidence_warnings=evidence_warnings,
            )

        present = {item.normalized_parameter for item in advice.recommended_parameters}
        required = self._required_parameters(scene)
        missing = [parameter for parameter in required if parameter not in present]

        if missing:
            missing_names = "、".join(PARAMETER_CN_NAMES.get(item, item) for item in missing)
            warnings.append(f"建议中缺少关键参数：{missing_names}。")

        if rule_recommendation:
            missing_rule_parameters = [
                parameter
                for parameter in rule_recommendation.recommended_range
                if parameter in PARAMETER_CN_NAMES and parameter not in present
            ]
            if missing_rule_parameters:
                missing_names = "、".join(
                    PARAMETER_CN_NAMES.get(item, item) for item in missing_rule_parameters
                )
                warnings.append(f"建议中未覆盖规则引擎推荐参数：{missing_names}。")

        for item in advice.recommended_parameters:
            if not item.value:
                warnings.append(f"{item.parameter} 缺少推荐值。")
            if not item.reason:
                warnings.append(f"{item.parameter} 缺少原因解释。")
            if self._looks_like_single_numeric_value(item.value):
                warnings.append(f"{item.parameter} 可能是单点值，建议改成范围或调整策略。")

        if not advice.priority:
            warnings.append("缺少调参优先级。")
        if not advice.risks:
            warnings.append("缺少风险提醒。")
        if not advice.alternatives:
            warnings.append("缺少替代方案。")

        valid_evidence_refs = self._valid_evidence_refs(evidences)
        referenced = {item.strip() for item in advice.evidence_ids if item.strip()}
        unknown_refs = sorted(ref for ref in referenced if ref not in valid_evidence_refs)
        if unknown_refs:
            evidence_warnings.append(f"引用了未检索到的 evidence_ids：{unknown_refs}。")
        if evidences and not referenced and not is_model_only:
            evidence_warnings.append("未引用检索证据 ID。")
        if is_model_only:
            evidence_warnings.append(MODEL_ONLY_NOTE)

        if scene.constraints.handheld is True:
            slow_shutter_values = [
                item.value
                for item in advice.recommended_parameters
                if item.normalized_parameter == "shutter_speed"
                and any(token in item.value for token in ["1/15", "1/8", "1/4", "1秒", "2秒", "8秒", "30秒"])
            ]
            if slow_shutter_values:
                warnings.append("用户可能手持拍摄，但快门建议偏慢，需要明确三脚架或防抖条件。")

        if rule_recommendation:
            self._check_rule_violations(advice, scene, rule_recommendation, warnings)

        return SelfCheckResult(
            passed=not warnings and not evidence_warnings,
            warnings=warnings,
            missing_parameters=missing,
            evidence_warnings=evidence_warnings,
        )

    @staticmethod
    def _required_parameters(scene: SceneAnalysis) -> list[str]:
        required = ["aperture", "shutter_speed", "iso", "white_balance", "focus"]
        if scene.lighting in {"backlight", "strong_sunlight"} or "protect_highlights" in scene.desired_effect:
            required.append("exposure_compensation")
        if scene.subject_motion == "fast_motion":
            required.extend(["focus", "shutter_speed"])
        if scene.scene_type in {"night_scene", "moving_water", "fireworks"}:
            required.append("tripod")
        return list(dict.fromkeys(required))

    @staticmethod
    def _looks_like_single_numeric_value(value: str) -> bool:
        text = value.strip()
        has_range_marker = any(marker in text for marker in ["~", "～", "-", "至", "到", "以上", "以下", ">=", "<=", "不低于", "左右"])
        if has_range_marker:
            return False
        return bool(re.fullmatch(r"(f/)?\d+(\.\d+)?(s|秒|mm|K|EV)?", text, flags=re.I))

    @staticmethod
    def _valid_evidence_refs(evidences: list[Evidence]) -> set[str]:
        refs: set[str] = set()
        for index, item in enumerate(evidences, start=1):
            refs.add(item.id)
            refs.add(f"E{index}")
            refs.add(f"e{index}")
            refs.add(f"[E{index}]")
            refs.add(f"[e{index}]")
        return refs

    @staticmethod
    def _check_rule_violations(
        advice: ParameterAdvice,
        scene: SceneAnalysis,
        rule_recommendation: RuleRecommendation,
        warnings: list[str],
    ) -> None:
        shutter_limit = rule_recommendation.numeric_limits.get("max_shutter_seconds")
        if shutter_limit:
            shutter_items = [
                item for item in advice.recommended_parameters if item.normalized_parameter == "shutter_speed"
            ]
            for item in shutter_items:
                slowest = slowest_shutter_seconds(item.value)
                if slowest and slowest > shutter_limit * 1.15:
                    warnings.append(
                        f"快门建议 {item.value} 慢于规则硬约束 "
                        f"{rule_recommendation.hard_constraints.get('shutter_speed', '')}。"
                    )

        for item in advice.recommended_parameters:
            if item.normalized_parameter != "aperture":
                continue
            apertures = parse_aperture_numbers(item.value)
            if not apertures:
                continue
            if "background_blur" in scene.desired_effect and min(apertures) >= 8:
                warnings.append("用户目标包含背景虚化，但光圈建议偏小，可能与规则目标冲突。")
            if "sharp_landscape" in scene.desired_effect and max(apertures) <= 2.8:
                warnings.append("用户目标包含大景深清晰，但光圈建议过大，可能与规则目标冲突。")

        for conflict in rule_recommendation.conflicts:
            if not any(conflict[:8] in item for item in advice.risks + advice.alternatives + advice.assumptions):
                warnings.append(f"规则引擎发现冲突但回答未充分解释：{conflict}")
