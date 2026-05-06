#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Computable photography rules derived from the authoritative rules file."""

from __future__ import annotations

from .parameter_parser import format_shutter, parse_focal_length_mm
from .schemas import SceneAnalysis


def infer_focal_length_mm(scene: SceneAnalysis) -> float:
    explicit = parse_focal_length_mm(scene.constraints.focal_length)
    if explicit:
        return explicit
    explicit = parse_focal_length_mm(scene.constraints.lens)
    if explicit:
        return explicit
    explicit = parse_focal_length_mm(scene.raw_user_intent)
    if explicit:
        return explicit

    if scene.scene_type in {"sports", "wildlife"}:
        return 200.0
    if scene.scene_type == "macro":
        return 100.0
    if scene.scene_type == "pet":
        return 85.0
    if scene.scene_type in {"portrait", "night_portrait", "low_light_portrait", "indoor_portrait"}:
        return 50.0
    if scene.scene_type in {"landscape", "architecture", "moving_water"}:
        return 24.0
    return 35.0


def conservative_safe_shutter_seconds(focal_length_mm: float) -> float:
    """Return a conservative handheld shutter limit from the 1/focal-length rule."""

    if focal_length_mm <= 16:
        return 1 / 30
    if focal_length_mm <= 24:
        return 1 / 60
    if focal_length_mm <= 35:
        return 1 / 60
    if focal_length_mm <= 50:
        return 1 / 100
    if focal_length_mm <= 85:
        return 1 / 160
    if focal_length_mm <= 135:
        return 1 / 200
    if focal_length_mm <= 200:
        return 1 / 250
    if focal_length_mm <= 300:
        return 1 / 500
    return 1 / 800


def motion_shutter_seconds(scene: SceneAnalysis) -> tuple[float | None, str]:
    raw = scene.raw_user_intent
    if any(token in raw for token in ["赛车", "高速", "飞鸟", "鸟类飞行"]):
        return 1 / 1000, "高速运动 / 鸟类飞行需要至少约 1/1000s"
    if scene.scene_type == "sports":
        return 1 / 500, "一般体育运动需要 1/500s ~ 1/2000s"
    if scene.scene_type == "pet":
        if scene.subject_motion == "fast_motion" or any(token in raw for token in ["跑", "奔跑", "跳"]):
            return 1 / 500, "宠物奔跑建议至少 1/500s"
        return 1 / 250, "宠物动作突然，静态也建议至少 1/250s"
    if any(token in raw for token in ["儿童", "孩子", "小孩"]):
        return 1 / 250, "儿童动作不可控，建议至少 1/250s"
    if scene.subject_motion == "fast_motion" or "freeze_motion" in scene.desired_effect:
        return 1 / 500, "快速主体或凝固动作目标建议至少 1/500s"
    if scene.subject_motion == "slow_motion":
        return 1 / 250, "行走或轻微运动建议至少 1/250s"
    if scene.subject == "person" or scene.scene_type in {
        "portrait",
        "night_portrait",
        "low_light_portrait",
        "daytime_portrait",
        "indoor_portrait",
        "backlit_scene",
    }:
        return 1 / 125, "人像需要防止轻微表情和身体移动，建议至少 1/100s ~ 1/125s"
    return None, ""


def required_handheld_shutter_seconds(scene: SceneAnalysis) -> tuple[float | None, list[str], list[str]]:
    """Return the maximum allowed shutter duration for handheld clarity."""

    if scene.constraints.tripod is True:
        return None, [], ["用户或场景允许三脚架，安全快门不作为硬性限制"]

    focal_length = infer_focal_length_mm(scene)
    safe_seconds = conservative_safe_shutter_seconds(focal_length)
    motion_seconds, motion_reason = motion_shutter_seconds(scene)
    limits = [safe_seconds]
    reasons = [f"按 {focal_length:g}mm 等效焦距估算，手持更稳妥快门约不慢于 {format_shutter(safe_seconds)}"]
    if motion_seconds:
        limits.append(motion_seconds)
        reasons.append(motion_reason)

    required = min(limits)
    assumptions: list[str] = []
    if not parse_focal_length_mm(scene.constraints.focal_length) and not parse_focal_length_mm(scene.raw_user_intent):
        assumptions.append(f"未提供明确焦距，按 {focal_length:g}mm 等效焦距估算安全快门")
    return required, reasons, assumptions


def is_low_light(scene: SceneAnalysis) -> bool:
    raw = scene.raw_user_intent
    return scene.lighting == "low_light" or any(
        token in raw for token in ["夜景", "晚上", "夜晚", "弱光", "暗光", "室内", "演唱会", "舞台"]
    )


def wants_background_blur(scene: SceneAnalysis) -> bool:
    raw = scene.raw_user_intent
    return "background_blur" in scene.desired_effect or any(
        token in raw for token in ["虚化", "浅景深", "奶油", "主体突出", "背景糊"]
    )


def wants_deep_depth(scene: SceneAnalysis) -> bool:
    raw = scene.raw_user_intent
    return "sharp_landscape" in scene.desired_effect or any(
        token in raw for token in ["前后都清楚", "远近都清楚", "大景深", "风景清晰", "建筑清晰"]
    )


def wants_motion_blur(scene: SceneAnalysis) -> bool:
    raw = scene.raw_user_intent
    return "motion_blur" in scene.desired_effect or any(
        token in raw for token in ["拖影", "光轨", "车流", "流水", "丝绢", "长曝光", "慢门", "轨迹"]
    )


def wants_low_noise(scene: SceneAnalysis) -> bool:
    raw = scene.raw_user_intent
    return "low_noise" in scene.desired_effect or any(token in raw for token in ["低噪", "画质最好", "画质", "干净"])


def wants_cinematic(scene: SceneAnalysis) -> bool:
    raw = scene.raw_user_intent
    return "cinematic" in scene.desired_effect or any(token in raw for token in ["电影感", "氛围感", "暗调"])

