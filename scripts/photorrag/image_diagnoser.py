#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnose the uploaded photo by comparing EXIF facts with rule output."""

from __future__ import annotations

from .constants import PARAMETER_CN_NAMES
from .parameter_parser import parse_aperture_numbers, parse_iso_values, slowest_shutter_seconds
from .schemas import ExifInfo, ImageDiagnosis, RuleRecommendation, SceneAnalysis, VisionAnalysis


class ImageDiagnoser:
    def diagnose(
        self,
        exif_info: ExifInfo | None,
        vision: VisionAnalysis | None,
        scene: SceneAnalysis,
        rule: RuleRecommendation,
    ) -> ImageDiagnosis:
        issues: list[str] = []
        mismatches: list[str] = []
        fixes: list[str] = []
        assumptions: list[str] = []

        if vision and vision.enabled and not vision.error:
            issues.extend(_vision_issue_labels(vision))
        elif vision and vision.error:
            assumptions.append(vision.error)

        current_parameters = _current_parameters(exif_info)
        has_current_parameters = bool(current_parameters)

        if not exif_info or not exif_info.has_exif:
            assumptions.append("未读取到 EXIF，无法判断当前实际光圈、快门、ISO 和焦距。")
            if not fixes:
                fixes.extend(_generic_fixes_from_rule(rule))
            return ImageDiagnosis(
                issues=_dedupe(issues),
                current_parameters=current_parameters,
                parameter_mismatches=[],
                suggested_fixes=_dedupe(fixes),
                assumptions=_dedupe(assumptions),
                severity="medium" if issues else "low",
                has_current_parameters=False,
            )

        self._check_shutter(exif_info, rule, mismatches, fixes)
        self._check_aperture(exif_info, scene, rule, mismatches, fixes)
        self._check_iso(exif_info, vision, scene, rule, mismatches, fixes)
        self._check_exposure_and_color(exif_info, vision, rule, mismatches, fixes)

        if not mismatches and not issues:
            assumptions.append("当前 EXIF 未显示明显参数冲突，建议更多参考用户目标和画面审美微调。")

        severity = "high" if any("快门" in item or "明显偏慢" in item for item in mismatches) else "medium"
        if not mismatches and not issues:
            severity = "low"

        return ImageDiagnosis(
            issues=_dedupe(issues),
            current_parameters=current_parameters,
            parameter_mismatches=_dedupe(mismatches),
            suggested_fixes=_dedupe(fixes or _generic_fixes_from_rule(rule)),
            assumptions=_dedupe(assumptions + exif_info.warnings),
            severity=severity,
            has_current_parameters=has_current_parameters,
        )

    @staticmethod
    def _check_shutter(
        exif_info: ExifInfo,
        rule: RuleRecommendation,
        mismatches: list[str],
        fixes: list[str],
    ) -> None:
        shutter_limit = rule.numeric_limits.get("max_shutter_seconds")
        current = slowest_shutter_seconds(exif_info.shutter_speed)
        if shutter_limit and current and current > shutter_limit * 1.15:
            constraint = rule.hard_constraints.get("shutter_speed", "")
            mismatches.append(f"当前快门 {exif_info.shutter_speed} 慢于规则安全范围，{constraint}")
            fixes.append(f"把快门提高到 {rule.recommended_range.get('shutter_speed', constraint or '更安全的速度')}")

    @staticmethod
    def _check_aperture(
        exif_info: ExifInfo,
        scene: SceneAnalysis,
        rule: RuleRecommendation,
        mismatches: list[str],
        fixes: list[str],
    ) -> None:
        current_values = parse_aperture_numbers(exif_info.aperture)
        recommended_values = parse_aperture_numbers(rule.recommended_range.get("aperture", ""))
        if not current_values or not recommended_values:
            return

        current = current_values[0]
        min_recommended = min(recommended_values)
        max_recommended = max(recommended_values)
        wants_blur_or_light = (
            "background_blur" in scene.desired_effect
            or scene.lighting == "low_light"
            or "portrait" in scene.scene_type
        )
        wants_depth = "sharp_landscape" in scene.desired_effect or scene.scene_type in {"landscape", "architecture"}

        if wants_blur_or_light and current > max_recommended * 1.15:
            mismatches.append(
                f"当前光圈 {exif_info.aperture} 相比推荐 {rule.recommended_range.get('aperture')} 偏小，"
                "不利于进光和背景虚化。"
            )
            fixes.append(f"优先把光圈开到 {rule.recommended_range.get('aperture')} 附近。")
        elif wants_depth and current < min_recommended * 0.85:
            mismatches.append(
                f"当前光圈 {exif_info.aperture} 相比推荐 {rule.recommended_range.get('aperture')} 偏大，"
                "可能导致景深不足。"
            )
            fixes.append(f"收小光圈到 {rule.recommended_range.get('aperture')}，必要时配合三脚架。")

    @staticmethod
    def _check_iso(
        exif_info: ExifInfo,
        vision: VisionAnalysis | None,
        scene: SceneAnalysis,
        rule: RuleRecommendation,
        mismatches: list[str],
        fixes: list[str],
    ) -> None:
        current_iso = _iso_int(exif_info.iso)
        recommended_iso = parse_iso_values(rule.recommended_range.get("iso", ""))
        if not current_iso or not recommended_iso:
            return

        min_iso = min(recommended_iso)
        max_iso = max(recommended_iso)
        issue_text = _vision_issue_text(vision)
        if current_iso < min_iso and (scene.lighting == "low_light" or "underexposure" in issue_text):
            mismatches.append(
                f"当前 ISO {current_iso} 低于弱光推荐起点 {min_iso}，如果画面偏暗或快门过慢，可以适当提高。"
            )
            fixes.append(f"在保证快门的前提下把 ISO 提到 {rule.recommended_range.get('iso')}。")
        if current_iso > max_iso * 1.5 and ("noise" in issue_text or "low_noise" in scene.desired_effect):
            mismatches.append(f"当前 ISO {current_iso} 较高，可能带来明显噪点。")
            fixes.append("如果主体允许，优先增加光线、开大光圈或使用稳定支撑，再降低 ISO。")

    @staticmethod
    def _check_exposure_and_color(
        exif_info: ExifInfo,
        vision: VisionAnalysis | None,
        rule: RuleRecommendation,
        mismatches: list[str],
        fixes: list[str],
    ) -> None:
        issue_text = _vision_issue_text(vision)
        if "underexposure" in issue_text or "dark" in issue_text:
            mismatches.append("视觉分析提示照片偏暗，需要提高有效曝光或改善补光。")
            fixes.append("优先开大光圈、保证安全快门后提高 ISO；必要时使用补光。")
        if "overexposure" in issue_text or "highlight" in issue_text:
            compensation = rule.recommended_range.get("exposure_compensation", "适当降低曝光补偿")
            mismatches.append("视觉分析提示高光过亮或过曝，需要保护亮部细节。")
            fixes.append(f"尝试 {compensation}，并检查直方图和高光警告。")
        if "color_cast" in issue_text or exif_info.white_balance == "Manual":
            wb = rule.recommended_range.get("white_balance", "Auto / 自定义白平衡")
            mismatches.append("照片可能存在白平衡偏色或固定白平衡不匹配。")
            fixes.append(f"白平衡可尝试 {wb}，以主体肤色或环境氛围为准。")


def _current_parameters(exif_info: ExifInfo | None) -> dict[str, str]:
    if not exif_info:
        return {}
    rows = {
        "camera_model": exif_info.camera_model,
        "lens_model": exif_info.lens_model,
        "focal_length": exif_info.focal_length,
        "focal_length_35mm": exif_info.focal_length_35mm,
        "aperture": exif_info.aperture,
        "shutter_speed": exif_info.shutter_speed,
        "iso": str(exif_info.iso),
        "exposure_compensation": exif_info.exposure_compensation,
        "white_balance": exif_info.white_balance,
        "flash": exif_info.flash,
        "metering_mode": exif_info.metering_mode,
    }
    return {
        PARAMETER_CN_NAMES.get(key, key): value
        for key, value in rows.items()
        if value and value != "unknown"
    }


def _vision_issue_labels(vision: VisionAnalysis) -> list[str]:
    labels = []
    for issue in vision.image_quality_issue:
        if issue and issue != "none":
            labels.append(issue)
    for item in [vision.exposure_quality, vision.color_cast, vision.blur_reason]:
        if item and item != "unknown" and item != "normal":
            labels.append(item)
    return labels


def _vision_issue_text(vision: VisionAnalysis | None) -> str:
    if not vision or not vision.enabled or vision.error:
        return ""
    return " ".join(_vision_issue_labels(vision)).lower()


def _iso_int(value: int | str) -> int | None:
    if isinstance(value, int):
        return value
    text = str(value).strip()
    return int(text) if text.isdigit() else None


def _generic_fixes_from_rule(rule: RuleRecommendation) -> list[str]:
    fixes = []
    for key in ["aperture", "shutter_speed", "iso", "white_balance", "focus"]:
        value = rule.recommended_range.get(key)
        if value:
            name = PARAMETER_CN_NAMES.get(key, key)
            fixes.append(f"{name} 可从 {value} 作为起点。")
    return fixes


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
