#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Map structured English labels to Chinese retrieval vocabulary."""

from __future__ import annotations

from .schemas import SceneAnalysis


SCENE_TERMS = {
    "night_portrait": ["夜景人像", "弱光人像", "街边人像", "霓虹灯人像"],
    "low_light_portrait": ["弱光人像", "夜景人像", "暗光人像"],
    "daytime_portrait": ["日间人像", "白天人像", "户外人像"],
    "indoor_portrait": ["室内人像", "室内弱光人像", "室内肖像"],
    "portrait": ["人像", "人物肖像", "拍人"],
    "landscape": ["风景", "风光摄影", "大景深风景"],
    "night_scene": ["夜景", "城市夜景", "夜晚风光"],
    "sports": ["运动摄影", "体育摄影", "高速运动"],
    "indoor_sports": ["室内运动", "室内体育", "弱光运动"],
    "pet": ["宠物摄影", "猫狗拍摄", "运动宠物"],
    "wildlife": ["野生动物", "鸟类摄影", "动物摄影"],
    "macro": ["微距", "近摄", "花草昆虫特写"],
    "food_photography": ["美食摄影", "食物拍摄", "菜品拍摄"],
    "street": ["街头摄影", "街拍", "日常抓拍"],
    "moving_water": ["流水慢门", "瀑布溪流", "水流长曝光"],
    "fireworks": ["烟花", "夜间烟花", "烟花拍摄"],
    "astro": ["星空摄影", "银河拍摄", "星野摄影"],
    "traffic_trails": ["车流光轨", "城市夜景长曝光", "车轨拍摄"],
    "snow_scene": ["雪景", "沙滩白色场景", "大面积白色测光"],
    "backlit_scene": ["逆光场景", "背光拍摄", "高反差场景"],
    "architecture": ["建筑摄影", "室内建筑", "城市建筑"],
    "live_performance": ["舞台演出", "现场演出", "舞台弱光"],
    "stage_performance": ["舞台演出", "舞台人像", "演唱会摄影"],
    "low_light": ["弱光场景", "暗光拍摄", "低照度"],
    "general": ["摄影参数", "相机设置"],
}

LIGHTING_TERMS = {
    "low_light": ["弱光", "暗光", "夜晚", "低照度"],
    "daylight": ["日光", "白天", "自然光"],
    "strong_sunlight": ["强光", "大太阳", "强烈日光"],
    "backlight": ["逆光", "背光", "高反差"],
    "side_light": ["侧光", "侧面光"],
    "mixed_light": ["混合光", "复杂光源", "室内灯光"],
    "warm_light": ["暖光", "钨丝灯", "暖色灯光"],
    "cloudy": ["阴天", "漫射光"],
    "unknown": [],
}

SUBJECT_TERMS = {
    "person": ["人物", "人像", "面部"],
    "portrait": ["人像", "人物", "肖像"],
    "landscape": ["风景", "远近景物"],
    "sports": ["运动主体", "高速主体"],
    "pet": ["宠物", "猫狗"],
    "wildlife": ["动物", "鸟类"],
    "general": [],
}

EFFECT_TERMS = {
    "background_blur": ["背景虚化", "浅景深", "焦外虚化", "主体突出"],
    "cinematic": ["电影感", "氛围感", "暗调", "冷暖对比"],
    "freeze_motion": ["凝固运动", "定格动作", "防止运动模糊"],
    "motion_blur": ["动态模糊", "慢门效果", "运动轨迹"],
    "sharp_landscape": ["大景深清晰", "远近都清楚", "风景锐利"],
    "natural_skin_tone": ["自然肤色", "肤色还原"],
    "low_noise": ["低噪点", "高画质", "控制噪点"],
    "protect_highlights": ["保护高光", "避免过曝", "霓虹灯不过曝"],
    "accurate_color": ["准确色彩", "色彩还原", "避免偏色"],
    "clear_subject": ["主体清晰", "焦点准确", "人物清晰"],
    "correct_exposure": ["准确曝光", "曝光平衡"],
    "detail_texture": ["细节纹理", "质感"],
}

PARAMETER_TERMS = {
    "aperture": ["光圈", "大光圈", "景深"],
    "shutter_speed": ["快门", "快门速度", "安全快门"],
    "iso": ["ISO", "感光度", "噪点"],
    "white_balance": ["白平衡", "色温", "偏色"],
    "exposure_compensation": ["曝光补偿", "高光", "欠曝"],
    "focus": ["对焦", "眼部对焦", "单点对焦"],
    "metering": ["测光", "点测光", "中央重点测光"],
    "flash": ["闪光灯", "补光", "慢速同步"],
    "focal_length": ["焦距", "中长焦", "空间压缩"],
    "dynamic_range": ["动态范围", "高光暗部"],
    "tripod": ["三脚架", "稳定", "防抖"],
    "film_simulation": ["胶片模拟", "色彩风格"],
}

DEFAULT_PARAMETERS = ["aperture", "shutter_speed", "iso", "white_balance", "focus"]


def build_retrieval_terms(scene: SceneAnalysis) -> dict[str, list[str]]:
    parameters = infer_parameter_types(scene)
    terms = {
        "scene_terms": SCENE_TERMS.get(scene.scene_type, [scene.scene_type.replace("_", " ")]),
        "lighting_terms": LIGHTING_TERMS.get(scene.lighting, []),
        "subject_terms": SUBJECT_TERMS.get(scene.subject, []),
        "effect_terms": _unique(
            term
            for effect in scene.desired_effect
            for term in EFFECT_TERMS.get(effect, [effect.replace("_", " ")])
        ),
        "parameter_terms": _unique(
            term
            for parameter in parameters
            for term in PARAMETER_TERMS.get(parameter, [parameter.replace("_", " ")])
        ),
        "avoid_terms": build_avoid_terms(scene),
    }
    return terms


def infer_parameter_types(scene: SceneAnalysis) -> list[str]:
    params = list(DEFAULT_PARAMETERS)

    if scene.scene_type in {"night_portrait", "low_light_portrait"}:
        params = [
            "aperture",
            "focal_length",
            "focus",
            "shutter_speed",
            "iso",
            "white_balance",
            "exposure_compensation",
            "metering",
        ]
    elif scene.scene_type in {"landscape", "night_scene", "moving_water", "fireworks", "astro", "traffic_trails"}:
        params = ["aperture", "shutter_speed", "iso", "tripod", "focus", "white_balance"]
    elif scene.scene_type in {"sports", "indoor_sports", "pet", "wildlife"}:
        params = ["shutter_speed", "focus", "iso", "aperture", "focal_length"]

    if "background_blur" in scene.desired_effect:
        params.extend(["aperture", "focal_length", "focus"])
    if scene.subject_motion == "fast_motion" or "freeze_motion" in scene.desired_effect:
        params.extend(["shutter_speed", "focus", "iso"])
    if scene.lighting in {"backlight", "strong_sunlight"} or "protect_highlights" in scene.desired_effect:
        params.extend(["exposure_compensation", "metering", "dynamic_range"])
    if scene.constraints.tripod is True and "tripod" not in params:
        params.append("tripod")

    return _unique(params)


def build_seed_queries(scene: SceneAnalysis, terms: dict[str, list[str]] | None = None) -> list[str]:
    terms = terms or build_retrieval_terms(scene)
    scene_term = _first(terms.get("scene_terms"), "摄影场景")
    lighting_term = _first(terms.get("lighting_terms"), "")
    effect_terms = terms.get("effect_terms", [])

    if scene.scene_type in {"night_portrait", "low_light_portrait"}:
        queries = [
            "夜景人像 背景虚化 光圈 焦距 对焦",
            "夜景人像 手持 安全快门 ISO",
            "霓虹灯人像 白平衡 曝光补偿",
        ]
        if "cinematic" in scene.desired_effect:
            queries.append("弱光街拍人像 电影感 参数设置")
        if scene.constraints.tripod is True:
            queries.append("夜景人像 三脚架 低ISO 曝光")
        return _unique(queries)

    effect_text = " ".join(effect_terms[:3])
    queries = [
        " ".join(part for part in [scene_term, effect_text, "参数设置"] if part).strip(),
        " ".join(part for part in [scene_term, lighting_term, "光圈 快门 ISO"] if part).strip(),
        f"{scene_term} 对焦 白平衡 曝光",
    ]
    return _unique(query for query in queries if query)


def build_avoid_terms(scene: SceneAnalysis) -> list[str]:
    if scene.scene_type not in {"night_portrait", "low_light_portrait", "portrait"}:
        return []
    if "motion_blur" in scene.desired_effect or scene.constraints.tripod is True:
        return []
    return ["长曝光", "B门", "车轨", "光轨", "星轨", "延时摄影", "流水慢门", "1秒到30秒"]


def _first(values: list[str] | None, default: str = "") -> str:
    return values[0] if values else default


def _unique(values) -> list[str]:
    results: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        results.append(text)
    return results
