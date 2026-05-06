#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conservative fallback heuristics for parsing and query generation."""

from __future__ import annotations

from .schemas import QueryPlan, SceneAnalysis, UserConstraints


SCENE_CN = {
    "night_portrait": "夜景人像",
    "low_light_portrait": "弱光人像",
    "daytime_portrait": "日间人像",
    "indoor_portrait": "室内人像",
    "portrait": "人像",
    "landscape": "风景",
    "night_scene": "夜景",
    "sports": "运动摄影",
    "pet": "宠物摄影",
    "wildlife": "野生动物",
    "macro": "微距",
    "food_photography": "美食摄影",
    "street": "街头摄影",
    "moving_water": "流水慢门",
    "fireworks": "烟花",
    "astro": "星空摄影",
    "traffic_trails": "车流光轨",
    "snow_scene": "雪景/沙滩",
    "backlit_scene": "逆光场景",
    "architecture": "建筑摄影",
    "live_performance": "舞台演出",
    "low_light": "弱光场景",
    "general": "通用场景",
}

LIGHTING_CN = {
    "low_light": "弱光",
    "daylight": "日光",
    "strong_sunlight": "强光",
    "backlight": "逆光",
    "side_light": "侧光",
    "mixed_light": "混合光",
    "warm_light": "暖光",
    "cloudy": "阴天",
    "unknown": "",
}

EFFECT_CN = {
    "background_blur": "背景虚化",
    "cinematic": "电影感",
    "freeze_motion": "凝固运动",
    "motion_blur": "动态模糊",
    "sharp_landscape": "大景深清晰",
    "natural_skin_tone": "自然肤色",
    "low_noise": "低噪点",
    "protect_highlights": "保护高光",
    "accurate_color": "准确色彩",
    "clear_subject": "主体清晰",
    "correct_exposure": "准确曝光",
}


def heuristic_scene_parse(user_input: str) -> SceneAnalysis:
    text = user_input.lower()

    scene_type = "general"
    subject = "general"
    lighting = "unknown"
    motion = "unknown"
    effects: list[str] = []
    problem = "unknown"

    if any(word in user_input for word in ["夜景人像", "晚上拍人", "夜晚人像", "霓虹"]):
        scene_type = "night_portrait"
        subject = "person"
        lighting = "low_light"
    elif any(word in user_input for word in ["人像", "人物", "拍人", "肖像"]):
        scene_type = "portrait"
        subject = "person"
    elif any(word in user_input for word in ["风景", "山", "海", "远处", "近处都清楚"]):
        scene_type = "landscape"
        subject = "landscape"
    elif any(word in user_input for word in ["运动", "体育", "比赛", "跑步", "篮球", "足球"]):
        scene_type = "sports"
        subject = "sports"
        motion = "fast_motion"
    elif any(word in user_input for word in ["宠物", "猫", "狗"]):
        scene_type = "pet"
        subject = "pet"
        motion = "fast_motion"
    elif any(word in user_input for word in ["微距", "花", "昆虫", "特写"]):
        scene_type = "macro"
    elif any(word in user_input for word in ["美食", "食物", "菜品"]):
        scene_type = "food_photography"
    elif any(word in user_input for word in ["烟花"]):
        scene_type = "fireworks"
        lighting = "low_light"
    elif any(word in user_input for word in ["星空", "银河", "星野"]):
        scene_type = "astro"
        lighting = "low_light"
        effects.append("low_noise")
    elif any(word in user_input for word in ["车流", "车轨", "光轨"]):
        scene_type = "traffic_trails"
        lighting = "low_light"
        effects.append("motion_blur")
    elif any(word in user_input for word in ["雪景", "沙滩", "白色场景"]):
        scene_type = "snow_scene"
    elif any(word in user_input for word in ["车流", "光轨", "星轨", "长曝光"]):
        scene_type = "night_scene"
        lighting = "low_light"
        effects.append("motion_blur")

    if any(word in user_input for word in ["晚上", "夜晚", "夜景", "暗", "弱光", "室内"]):
        lighting = "low_light"
    if any(word in user_input for word in ["逆光", "背光"]):
        lighting = "backlight"
        effects.append("protect_highlights")
    if any(word in user_input for word in ["晴天", "白天", "阳光"]):
        lighting = "daylight"
    if any(word in user_input for word in ["强光", "大太阳"]):
        lighting = "strong_sunlight"
    if any(word in user_input for word in ["混合光", "室内灯", "荧光灯"]):
        lighting = "mixed_light"

    if any(word in user_input for word in ["跑", "飞", "跳", "运动", "车", "鸟", "宠物"]):
        motion = "fast_motion"
    elif any(word in user_input for word in ["走", "缓慢"]):
        motion = "slow_motion"
    elif any(word in user_input for word in ["静物", "静止", "摆拍"]):
        motion = "static"

    if any(word in user_input for word in ["虚化", "背景糊", "浅景深"]):
        effects.append("background_blur")
    if any(word in user_input for word in ["电影感", "氛围", "暗调"]):
        effects.append("cinematic")
    if any(word in user_input for word in ["清晰", "不糊", "凝固", "定格"]):
        effects.append("clear_subject")
        if motion == "fast_motion":
            effects.append("freeze_motion")
    if any(word in user_input for word in ["噪点", "画质"]):
        effects.append("low_noise")
    if any(word in user_input for word in ["偏色", "肤色", "色彩"]):
        effects.append("accurate_color")

    if any(word in user_input for word in ["糊", "模糊", "不清楚"]):
        problem = "blur"
    elif any(word in user_input for word in ["太暗", "欠曝"]):
        problem = "underexposure"
    elif any(word in user_input for word in ["太亮", "过曝", "高光"]):
        problem = "overexposure"
    elif any(word in user_input for word in ["噪点"]):
        problem = "noise"
    elif any(word in user_input for word in ["偏色"]):
        problem = "color_cast"

    constraints = UserConstraints(
        handheld=True if any(word in user_input for word in ["手持", "不带三脚架"]) else "unknown",
        tripod=True if "三脚架" in user_input and "不带三脚架" not in user_input else "unknown",
        flash=True if "闪光" in user_input else "unknown",
    )

    deduped_effects = list(dict.fromkeys(effects))
    return SceneAnalysis(
        scene_type=scene_type,
        lighting=lighting,
        subject=subject,
        subject_motion=motion,
        desired_effect=deduped_effects,
        constraints=constraints,
        problem=problem,
        raw_user_intent=user_input,
    )


def heuristic_query_rewrite(scene: SceneAnalysis) -> QueryPlan:
    params = ["aperture", "shutter_speed", "iso", "white_balance", "focus"]
    if scene.subject_motion == "fast_motion" or "freeze_motion" in scene.desired_effect:
        params = ["shutter_speed", "focus", "iso", "aperture"]
    if scene.scene_type in {"landscape", "night_scene", "moving_water", "fireworks"}:
        params = ["shutter_speed", "aperture", "iso", "tripod", "focus"]
    if scene.lighting in {"backlight", "strong_sunlight"}:
        params.extend(["exposure_compensation", "metering", "dynamic_range"])
    if "background_blur" in scene.desired_effect:
        params.extend(["aperture", "focal_length", "focus"])

    params = list(dict.fromkeys(params))
    scene_cn = SCENE_CN.get(scene.scene_type, scene.scene_type.replace("_", " "))
    lighting_cn = LIGHTING_CN.get(scene.lighting, "")
    effect_cn = " ".join(EFFECT_CN.get(effect, effect) for effect in scene.desired_effect)

    if scene.scene_type in {"night_portrait", "low_light_portrait"}:
        queries = [
            "夜景人像 背景虚化 光圈 焦距",
            "夜景人像 手持 安全快门 ISO",
            "霓虹灯人像 白平衡 曝光补偿 对焦",
            "弱光人像 电影感 参数设置",
        ]
    else:
        queries = [
            f"{scene_cn} 相机参数 光圈 快门 ISO",
            f"{scene_cn} {effect_cn} 拍摄设置".strip(),
            f"{scene_cn} {lighting_cn} 对焦 白平衡 曝光".strip(),
        ]
    if scene.problem != "unknown":
        queries.append(f"{scene_cn} {scene.problem} 解决 参数调整")

    return QueryPlan(
        queries=list(dict.fromkeys(query for query in queries if query.strip())),
        filters={
            "scene_type": scene.scene_type,
            "lighting": scene.lighting,
            "subject": scene.subject,
            "effect_type": scene.desired_effect,
            "parameter_type": params,
        },
    )
