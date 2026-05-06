#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic rule engine for phase two of PhotoRAG."""

from __future__ import annotations

from .exposure_rules import (
    is_low_light,
    required_handheld_shutter_seconds,
    wants_background_blur,
    wants_cinematic,
    wants_deep_depth,
    wants_low_noise,
    wants_motion_blur,
)
from .parameter_parser import format_shutter
from .scene_presets import FALLBACK_PRESETS, SCENE_PRESETS, get_scene_preset
from .schemas import RuleRecommendation, SceneAnalysis


PROMPT_RECOMMENDED_PARAMETERS = {
    "aperture",
    "shutter_speed",
    "iso",
    "white_balance",
    "exposure_compensation",
    "focus",
    "metering",
    "flash",
    "focal_length",
    "support",
    "tripod",
    "drive_mode",
    "file_format",
}


def build_rule_prompt_context(rule: RuleRecommendation | None) -> dict[str, object]:
    """Build the compact rule context that is useful for answer generation.

    The full ``RuleRecommendation`` is still kept for rendering, debugging and
    numeric self-checks. This function intentionally excludes internal/debug
    fields such as applied rule ids, numeric limits, full diagnosis text and
    soft preferences because they tend to add noise to the generation prompt.
    """

    if rule is None:
        return {}

    context: dict[str, object] = {}
    recommended_range = {
        key: value
        for key, value in rule.recommended_range.items()
        if key in PROMPT_RECOMMENDED_PARAMETERS and value
    }
    if recommended_range:
        context["recommended_range"] = recommended_range

    if rule.hard_constraints:
        context["hard_constraints"] = {
            key: value for key, value in rule.hard_constraints.items() if value
        }

    if rule.conflicts:
        context["conflicts"] = rule.conflicts[:3]
    if rule.priority:
        context["priority"] = rule.priority[:5]
    if rule.warnings:
        context["warnings"] = rule.warnings[:3]
    if rule.assumptions:
        context["assumptions"] = rule.assumptions[:2]

    return context


class RuleEngine:
    """Combine scene presets, computable constraints, and conflict rules."""

    def evaluate(self, scene: SceneAnalysis) -> RuleRecommendation:
        preset_key = self._infer_preset_key(scene)
        preset = get_scene_preset(preset_key)

        recommended_range: dict[str, str] = {}
        hard_constraints: dict[str, str] = {}
        soft_preferences: dict[str, str] = {}
        priority: list[str] = []
        warnings: list[str] = []
        conflicts: list[str] = []
        diagnosis: list[str] = []
        assumptions: list[str] = []
        applied_rules: list[str] = []
        numeric_limits: dict[str, float] = {}

        if preset:
            recommended_range.update(preset.get("recommended_range", {}))
            priority.extend(preset.get("priority", []))
            warnings.extend(preset.get("warnings", []))
            applied_rules.append(f"scene_preset:{preset_key}")
        else:
            fallback_key = "portrait" if scene.subject == "person" else "general"
            recommended_range.update(FALLBACK_PRESETS[fallback_key])
            assumptions.append("场景信息不足，使用保守参数起点")
            applied_rules.append(f"fallback_preset:{fallback_key}")

        self._apply_effect_rules(scene, recommended_range, soft_preferences, priority, warnings, applied_rules)
        self._apply_lighting_rules(scene, recommended_range, soft_preferences, priority, warnings, applied_rules)
        self._apply_focus_rules(scene, recommended_range, warnings, applied_rules)
        self._apply_shutter_rules(
            scene=scene,
            preset_key=preset_key,
            recommended_range=recommended_range,
            hard_constraints=hard_constraints,
            diagnosis=diagnosis,
            assumptions=assumptions,
            applied_rules=applied_rules,
            numeric_limits=numeric_limits,
        )
        self._detect_conflicts(scene, preset_key, conflicts, warnings, applied_rules)

        return RuleRecommendation(
            recommended_range=recommended_range,
            hard_constraints=hard_constraints,
            soft_preferences=soft_preferences,
            priority=_dedupe(priority),
            warnings=_dedupe(warnings),
            conflicts=_dedupe(conflicts),
            diagnosis=_dedupe(diagnosis),
            applied_rules=_dedupe(applied_rules),
            assumptions=_dedupe(assumptions),
            numeric_limits=numeric_limits,
        )

    @staticmethod
    def _infer_preset_key(scene: SceneAnalysis) -> str:
        raw = scene.raw_user_intent
        if any(token in raw for token in ["星空", "银河", "星野"]):
            return "astro"
        if any(token in raw for token in ["车流", "光轨", "车轨"]):
            return "traffic_trails"
        if any(token in raw for token in ["雪景", "沙滩", "白色沙滩"]):
            return "snow_scene"
        if any(token in raw for token in ["舞台", "演唱会", "live", "现场演出"]):
            return "live_performance"
        if scene.scene_type == "stage_performance":
            return "live_performance"
        if scene.scene_type == "low_light" and scene.subject == "person":
            return "indoor_portrait" if "室内" in raw else "night_portrait"
        if scene.scene_type == "portrait" and scene.lighting == "daylight":
            return "daytime_portrait"
        if scene.scene_type == "portrait" and is_low_light(scene):
            return "indoor_portrait" if "室内" in raw else "night_portrait"
        if scene.scene_type == "night_scene" and wants_motion_blur(scene):
            return "traffic_trails"
        return scene.scene_type

    @staticmethod
    def _apply_effect_rules(
        scene: SceneAnalysis,
        recommended_range: dict[str, str],
        soft_preferences: dict[str, str],
        priority: list[str],
        warnings: list[str],
        applied_rules: list[str],
    ) -> None:
        if wants_background_blur(scene):
            if scene.scene_type == "food_photography":
                recommended_range["aperture"] = "f/2.8 ~ f/5.6"
            elif scene.scene_type == "pet":
                recommended_range["aperture"] = "f/2 ~ f/4"
            else:
                recommended_range["aperture"] = "f/1.4 ~ f/2.8"
            recommended_range.setdefault("focal_length", "50mm ~ 135mm 更利于虚化")
            soft_preferences["background_blur"] = "靠近主体，并让主体远离背景；不要只依赖大光圈"
            priority.extend(["开大光圈", "使用较长焦距", "靠近主体", "让主体远离背景", "使用眼部对焦"])
            warnings.extend(
                [
                    "f 值越小景深越浅，焦点误差会更明显",
                    "广角全身人像即使大光圈，背景虚化也可能不明显",
                ]
            )
            applied_rules.append("effect:background_blur")

        if wants_deep_depth(scene):
            recommended_range["aperture"] = "f/8 ~ f/11"
            recommended_range.setdefault("iso", "100 ~ 400")
            recommended_range.setdefault("focus", "单点 AF / 手动对焦 / 超焦距思路")
            priority.extend(["确保光圈提供足够景深", "使用较低 ISO", "必要时使用三脚架"])
            warnings.append("f/16、f/22 虽可增加景深，但可能因衍射导致画质变软")
            applied_rules.append("effect:deep_depth")

        if wants_motion_blur(scene):
            if scene.scene_type == "moving_water":
                recommended_range["shutter_speed"] = "1/4s ~ 2s，海浪雾化可 1s ~ 10s"
            elif scene.scene_type == "night_scene":
                recommended_range["shutter_speed"] = "5s ~ 30s"
            else:
                recommended_range["shutter_speed"] = "1/30s ~ 1s，按拖影程度试拍"
            recommended_range.setdefault("support", "三脚架或稳定支撑")
            soft_preferences["motion_blur"] = "慢门需要稳定支撑；追随拍摄建议连拍并多次尝试"
            applied_rules.append("effect:motion_blur")

        if wants_cinematic(scene):
            recommended_range.setdefault("exposure_compensation", "-0.3EV ~ -0.7EV，用于保护高光和保留氛围")
            soft_preferences["cinematic"] = "不必强行把夜景完全提亮，优先避免高光溢出和人物糊掉"
            priority.extend(["保留环境光氛围", "适当负曝光补偿保护高光", "白平衡可略偏冷或偏暖"])
            applied_rules.append("effect:cinematic")

        if wants_low_noise(scene):
            soft_preferences["low_noise"] = "优先低 ISO，但不能牺牲安全快门或主体运动快门"
            priority.append("在不影响清晰度的前提下降低 ISO")
            applied_rules.append("effect:low_noise")

    @staticmethod
    def _apply_lighting_rules(
        scene: SceneAnalysis,
        recommended_range: dict[str, str],
        soft_preferences: dict[str, str],
        priority: list[str],
        warnings: list[str],
        applied_rules: list[str],
    ) -> None:
        if is_low_light(scene):
            recommended_range.setdefault("iso", "800 ~ 3200，运动或舞台可到 6400")
            if scene.scene_type not in {"landscape", "moving_water", "macro", "astro", "traffic_trails"}:
                recommended_range.setdefault("aperture", "f/1.8 ~ f/2.8")
            priority.extend(["先开大光圈", "保证快门不低于安全快门 / 主体运动快门", "必要时提高 ISO"])
            warnings.append("弱光下不要为了低 ISO 把手持快门降到明显不安全范围")
            applied_rules.append("lighting:low_light")

        if scene.lighting == "backlight" or scene.scene_type == "backlit_scene":
            recommended_range["exposure_compensation"] = "+0.3EV ~ +1.3EV 提亮人脸；剪影则使用负补偿"
            recommended_range["metering"] = "点测光 / 中央重点 / 人脸优先测光"
            warnings.append("逆光人像需要在人脸曝光和背景高光之间取舍")
            applied_rules.append("lighting:backlight")

        if scene.lighting == "strong_sunlight":
            recommended_range.setdefault("iso", "100")
            recommended_range.setdefault("exposure_compensation", "强高光可 -0.3EV，或按人脸曝光后检查高光")
            warnings.append("强阳光下大光圈可能超出最高快门限制，需要降低 ISO 或使用 ND")
            applied_rules.append("lighting:strong_sunlight")

        if scene.lighting == "mixed_light":
            recommended_range["white_balance"] = "Auto / 自定义白平衡；主体肤色优先或环境氛围优先"
            warnings.append("混合光源下不存在唯一正确白平衡，应允许创作性取舍")
            applied_rules.append("lighting:mixed_light")

        if "protect_highlights" in scene.desired_effect:
            recommended_range.setdefault("exposure_compensation", "-0.3EV ~ -1EV")
            soft_preferences["highlight_protection"] = "高光溢出比阴影偏暗更难恢复时，应优先保护高光"
            applied_rules.append("effect:protect_highlights")

    @staticmethod
    def _apply_focus_rules(
        scene: SceneAnalysis,
        recommended_range: dict[str, str],
        warnings: list[str],
        applied_rules: list[str],
    ) -> None:
        if scene.subject_motion == "fast_motion" or scene.scene_type in {"sports", "pet", "wildlife"}:
            if scene.scene_type == "pet":
                recommended_range["focus"] = "动物眼部 AF / AF-C"
            else:
                recommended_range["focus"] = "AF-C / 连续 AF / 跟踪 AF"
            warnings.append("运动模糊和对焦失败是两类问题，需要同时检查快门速度和对焦模式")
            applied_rules.append("focus:moving_subject")
        elif scene.subject == "person" or "portrait" in scene.scene_type:
            recommended_range.setdefault("focus", "人眼识别 AF / 单点 AF")
            applied_rules.append("focus:portrait")
        elif scene.scene_type in {"landscape", "architecture"}:
            recommended_range.setdefault("focus", "单点 AF / 手动对焦 / 超焦距思路")
            applied_rules.append("focus:deep_depth")

    @staticmethod
    def _apply_shutter_rules(
        scene: SceneAnalysis,
        preset_key: str,
        recommended_range: dict[str, str],
        hard_constraints: dict[str, str],
        diagnosis: list[str],
        assumptions: list[str],
        applied_rules: list[str],
        numeric_limits: dict[str, float],
    ) -> None:
        if preset_key in {"astro", "traffic_trails", "moving_water"} or wants_motion_blur(scene):
            if scene.constraints.handheld is True:
                hard_constraints["support"] = "该场景需要三脚架或稳定支撑，手持慢门容易整张画面模糊"
            applied_rules.append("shutter:long_exposure")
            return

        required, reasons, shutter_assumptions = required_handheld_shutter_seconds(scene)
        if not required:
            return
        label = format_shutter(required)
        recommended_range["shutter_speed"] = f">= {label}"
        hard_constraints["shutter_speed"] = f"手持或主体清晰目标下，快门不应慢于 {label}"
        numeric_limits["max_shutter_seconds"] = required
        diagnosis.extend(reasons)
        assumptions.extend(shutter_assumptions)
        if scene.constraints.handheld == "unknown" and scene.constraints.tripod is not True:
            assumptions.append("未明确是否使用三脚架，按普通手持拍摄给出安全快门约束")
        applied_rules.append("shutter:safe_handheld")

    @staticmethod
    def _detect_conflicts(
        scene: SceneAnalysis,
        preset_key: str,
        conflicts: list[str],
        warnings: list[str],
        applied_rules: list[str],
    ) -> None:
        if wants_background_blur(scene) and wants_deep_depth(scene):
            conflicts.append("背景虚化 / 主体突出 与 前后都清楚 / 大景深目标存在冲突，需要明确优先级")
        if "freeze_motion" in scene.desired_effect and wants_motion_blur(scene):
            conflicts.append("凝固运动 与 运动拖影目标冲突，不能用同一组快门同时满足")
        if scene.constraints.handheld is True and (preset_key in {"astro", "traffic_trails", "moving_water"} or wants_motion_blur(scene)):
            conflicts.append("用户手持拍摄与慢门 / 长曝光目标冲突，建议使用三脚架、稳定支撑或改为追随拍摄")
        if wants_low_noise(scene) and is_low_light(scene) and (
            scene.subject_motion == "fast_motion" or scene.scene_type in {"sports", "pet", "live_performance"}
        ):
            conflicts.append("弱光、快速运动和低噪点难以同时满足，通常需要接受更高 ISO、补光或改变拍摄位置")
        if scene.scene_type == "macro" and wants_background_blur(scene):
            warnings.append("微距景深极浅，过大光圈可能导致主体大部分不清晰")
        if scene.scene_type == "landscape" and wants_background_blur(scene):
            conflicts.append("风光全局清晰与强背景虚化通常不匹配，需区分主体特写还是大景深风景")
        if conflicts:
            applied_rules.append("conflict_detection")


def _dedupe(items: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result
