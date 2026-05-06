#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fuse text intent, EXIF facts, and vision analysis into one scene object."""

from __future__ import annotations

from .schemas import ExifInfo, SceneAnalysis, VisionAnalysis


UNKNOWN_VALUES = {"", "unknown", "general"}


class SceneMerger:
    """Apply source priority: user intent > EXIF facts > vision > default preset."""

    def merge(
        self,
        user_input: str,
        text_scene: SceneAnalysis | None,
        exif_info: ExifInfo | None,
        vision: VisionAnalysis | None,
    ) -> SceneAnalysis:
        data = text_scene.to_dict() if text_scene else self._scene_from_vision(vision)
        raw_intent = self._build_raw_intent(user_input, exif_info, vision)

        if vision and vision.enabled and not vision.error:
            self._fill_missing_scene_fields(data, vision)
            data["desired_effect"] = self._merge_effects(
                data.get("desired_effect") or [],
                vision.inferred_effect,
                _effects_from_quality_issues(vision.image_quality_issue, vision.exposure_quality, vision.color_cast),
            )
            if data.get("problem", "unknown") == "unknown":
                data["problem"] = _problem_from_vision(vision)
        elif not data.get("desired_effect"):
            data["desired_effect"] = ["clear_subject", "correct_exposure", "accurate_color"]

        data["constraints"] = self._merge_constraints(data.get("constraints") or {}, exif_info)
        return SceneAnalysis.from_dict(data, raw_user_intent=raw_intent)

    @staticmethod
    def _scene_from_vision(vision: VisionAnalysis | None) -> dict:
        if vision and vision.enabled and not vision.error:
            return {
                "scene_type": vision.scene_type,
                "lighting": vision.lighting,
                "subject": vision.subject,
                "subject_motion": vision.subject_motion,
                "desired_effect": vision.inferred_effect,
                "problem": _problem_from_vision(vision),
                "constraints": {},
            }
        return {
            "scene_type": "general",
            "lighting": "unknown",
            "subject": "general",
            "subject_motion": "unknown",
            "desired_effect": ["clear_subject", "correct_exposure", "accurate_color"],
            "problem": "unknown",
            "constraints": {},
        }

    @staticmethod
    def _fill_missing_scene_fields(data: dict, vision: VisionAnalysis) -> None:
        if data.get("scene_type") in UNKNOWN_VALUES:
            data["scene_type"] = vision.scene_type
        if data.get("lighting") in UNKNOWN_VALUES:
            data["lighting"] = vision.lighting
        if data.get("subject") in UNKNOWN_VALUES:
            data["subject"] = vision.subject
        if data.get("subject_motion") in UNKNOWN_VALUES:
            data["subject_motion"] = vision.subject_motion

    @staticmethod
    def _merge_effects(*groups: list[str]) -> list[str]:
        merged: list[str] = []
        seen: set[str] = set()
        for group in groups:
            for item in group:
                if not item or item in seen:
                    continue
                seen.add(item)
                merged.append(item)
        return merged

    @staticmethod
    def _merge_constraints(constraints: dict, exif_info: ExifInfo | None) -> dict:
        merged = dict(constraints)
        if not exif_info:
            return merged

        if exif_info.camera_model != "unknown":
            merged["camera_model"] = exif_info.camera_model
        if exif_info.lens_model != "unknown":
            merged["lens"] = exif_info.lens_model

        focal_length = (
            exif_info.focal_length_35mm
            if exif_info.focal_length_35mm != "unknown"
            else exif_info.focal_length
        )
        if focal_length != "unknown":
            merged["focal_length"] = focal_length

        flash = _flash_to_bool(exif_info.flash)
        if flash != "unknown":
            merged["flash"] = flash
        return merged

    @staticmethod
    def _build_raw_intent(
        user_input: str,
        exif_info: ExifInfo | None,
        vision: VisionAnalysis | None,
    ) -> str:
        if user_input.strip():
            return user_input.strip()

        parts = ["用户只上传照片，默认目标是主体清晰、曝光准确、色彩自然。"]
        if vision and vision.enabled and not vision.error:
            parts.append(
                "视觉判断："
                f"场景 {vision.scene_type}，光线 {vision.lighting}，主体 {vision.subject}，"
                f"问题 {', '.join(vision.image_quality_issue) if vision.image_quality_issue else 'unknown'}。"
            )
        if exif_info and exif_info.has_exif:
            parts.append(
                "EXIF 参数："
                f"{exif_info.aperture}，{exif_info.shutter_speed}，ISO {exif_info.iso}，"
                f"焦距 {exif_info.focal_length_35mm if exif_info.focal_length_35mm != 'unknown' else exif_info.focal_length}。"
            )
        return " ".join(parts)


def _effects_from_quality_issues(
    issues: list[str],
    exposure_quality: str = "unknown",
    color_cast: str = "unknown",
) -> list[str]:
    effects: list[str] = []
    issue_text = " ".join(issues + [exposure_quality, color_cast]).lower()
    if any(token in issue_text for token in ["blur", "motion", "focus"]):
        effects.append("clear_subject")
    if any(token in issue_text for token in ["underexposure", "dark", "overexposure", "exposure"]):
        effects.append("correct_exposure")
    if any(token in issue_text for token in ["overexposure", "highlight", "clipping"]):
        effects.append("protect_highlights")
    if any(token in issue_text for token in ["color", "cast", "yellow", "blue", "green"]):
        effects.append("accurate_color")
    if "noise" in issue_text:
        effects.append("low_noise")
    return effects


def _problem_from_vision(vision: VisionAnalysis) -> str:
    issue_text = " ".join(
        vision.image_quality_issue + [vision.exposure_quality, vision.color_cast, vision.blur_reason]
    ).lower()
    if any(token in issue_text for token in ["motion_blur", "focus_blur", "blur"]):
        return "blur"
    if "underexposure" in issue_text or "dark" in issue_text:
        return "underexposure"
    if "overexposure" in issue_text or "highlight" in issue_text:
        return "overexposure"
    if "noise" in issue_text:
        return "noise"
    if any(token in issue_text for token in ["color_cast", "yellow", "blue", "green"]):
        return "color_cast"
    return "unknown"


def _flash_to_bool(value: str) -> bool | str:
    text = (value or "").strip().lower()
    if text in {"fired", "on", "yes", "true"}:
        return True
    if text in {"off", "no", "false"}:
        return False
    return "unknown"
