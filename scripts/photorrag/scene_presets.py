#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Authoritative scene presets converted from the phase-two rules document."""

from __future__ import annotations

from typing import Any


ScenePreset = dict[str, Any]


SCENE_PRESETS: dict[str, ScenePreset] = {
    "night_portrait": {
        "name": "夜景人像",
        "recommended_range": {
            "aperture": "f/1.4 ~ f/2.8",
            "shutter_speed": ">= 1/100s ~ 1/125s",
            "iso": "800 ~ 3200，必要时可到 6400",
            "white_balance": "3200K ~ 4500K，或自动后微调",
            "exposure_compensation": "-0.3EV ~ -0.7EV",
            "focus": "人眼识别 AF / 单点 AF",
            "metering": "评价测光 + 高光检查；复杂光线可用点测光",
        },
        "priority": [
            "先保证人物清晰",
            "开大光圈增加进光和虚化",
            "快门不要低于人像安全快门",
            "画面偏暗时提高 ISO",
            "霓虹灯过曝时使用负曝光补偿",
        ],
        "warnings": [
            "不建议手持人像使用 1/30s 作为常规建议",
            "f/1.4 景深极浅，眼部对焦必须准确",
            "高 ISO 有噪点，但通常比人物糊掉更可接受",
        ],
    },
    "daytime_portrait": {
        "name": "白天人像",
        "recommended_range": {
            "aperture": "f/1.8 ~ f/4，环境人像可 f/4 ~ f/5.6",
            "shutter_speed": ">= 1/200s；儿童 / 动态 >= 1/500s",
            "iso": "100 ~ 400",
            "white_balance": "Daylight / Auto，约 5200K ~ 5600K",
            "exposure_compensation": "逆光 +0.3EV ~ +1EV；强高光可 -0.3EV",
            "focus": "人眼识别 AF / 单点 AF",
        },
        "warnings": [
            "正午强光下大光圈可能超出最高快门限制，需要降低 ISO 或使用 ND",
            "逆光人像需要在人脸曝光和背景高光之间取舍",
        ],
    },
    "indoor_portrait": {
        "name": "室内人像",
        "recommended_range": {
            "aperture": "f/1.8 ~ f/2.8",
            "shutter_speed": ">= 1/100s；儿童 >= 1/250s",
            "iso": "800 ~ 3200",
            "white_balance": "2800K ~ 4500K，视灯光而定",
            "exposure_compensation": "根据肤色和背景调整，通常 -0.3EV ~ +0.7EV",
            "focus": "人眼识别 AF / 单点 AF",
        },
        "warnings": [
            "室内灯光常有混合色温，白平衡可能偏黄或偏绿",
            "不要为了低 ISO 把快门降到 1/30s 以下拍人像",
        ],
    },
    "landscape": {
        "name": "风光摄影",
        "recommended_range": {
            "aperture": "f/8 ~ f/11，必要时 f/16",
            "shutter_speed": "根据光线决定；三脚架下可慢门",
            "iso": "100 ~ 400",
            "white_balance": "Daylight / Cloudy / Auto",
            "exposure_compensation": "高光多时 -0.3EV ~ -1EV",
            "focus": "单点 AF / 手动对焦 / 超焦距思路",
            "metering": "评价 / 矩阵测光 + 直方图",
        },
        "warnings": [
            "f/22 不应作为常规风光推荐，可能因衍射变软",
            "日出日落高反差场景应保护高光",
            "三脚架静态风光优先低 ISO，而不是盲目提高 ISO",
        ],
    },
    "street": {
        "name": "街拍",
        "recommended_range": {
            "aperture": "f/2.8 ~ f/8",
            "shutter_speed": ">= 1/250s，弱光可根据主体降低到 1/125s",
            "iso": "200 ~ 1600，夜间可 3200",
            "white_balance": "Auto，夜晚可 3200K ~ 4500K",
            "focus": "AF-C / 区域 AF / 预对焦",
            "metering": "评价测光，必要时曝光补偿",
        },
        "warnings": [
            "街拍中瞬间优先，快门过慢容易错失清晰画面",
            "如果用户追求纪实清晰，f/5.6 ~ f/8 更稳妥",
        ],
    },
    "sports": {
        "name": "运动摄影",
        "recommended_range": {
            "aperture": "f/2.8 ~ f/5.6",
            "shutter_speed": "1/500s ~ 1/2000s",
            "iso": "400 ~ 6400",
            "white_balance": "Auto 或按场馆灯光设定",
            "focus": "AF-C / 连续 AF / 跟踪 AF",
            "drive_mode": "高速连拍",
        },
        "priority": [
            "快门速度优先",
            "使用连续 AF / 跟踪 AF",
            "开启高速连拍",
            "大光圈增加进光",
            "提高 ISO 接受一定噪点",
        ],
        "warnings": [
            "室内运动光线不足时，提高 ISO 通常比降低快门更合理",
            "运动主体糊，优先检查快门是否过慢，再检查对焦模式",
        ],
    },
    "pet": {
        "name": "宠物摄影",
        "recommended_range": {
            "aperture": "f/2 ~ f/4",
            "shutter_speed": "静态 >= 1/250s；奔跑 >= 1/500s ~ 1/1000s",
            "iso": "400 ~ 3200",
            "white_balance": "Auto 或按环境光",
            "focus": "动物眼部 AF / AF-C",
            "drive_mode": "建议开启连拍",
        },
        "warnings": [
            "宠物动作突然，不能按静态人像快门处理",
            "大光圈下宠物眼睛必须清楚，否则观感会很差",
            "室内宠物拍摄常需要提高 ISO 或补光",
        ],
    },
    "food_photography": {
        "name": "美食摄影",
        "recommended_range": {
            "aperture": "f/2.8 ~ f/5.6",
            "shutter_speed": "手持 >= 1/焦距；建议 >= 1/60s ~ 1/125s",
            "iso": "100 ~ 800，弱光可 1600",
            "white_balance": "根据光源校正，避免食物偏绿/偏蓝",
            "exposure_compensation": "明亮风格可 +0.3EV ~ +0.7EV",
            "focus": "单点 AF，焦点放在主体食物关键部位",
        },
        "warnings": [
            "f/1.4 可能导致食物主体只有很小一部分清晰",
            "餐厅混合光源容易偏色，应注意白平衡",
            "俯拍需要更多景深，可使用 f/4 ~ f/8",
        ],
    },
    "macro": {
        "name": "微距摄影",
        "recommended_range": {
            "aperture": "f/5.6 ~ f/11，闪光辅助可 f/11 ~ f/16",
            "shutter_speed": "手持 >= 1/125s；昆虫动态 >= 1/250s",
            "iso": "100 ~ 800，弱光可提高",
            "focus": "手动对焦 / 单点 AF",
            "support": "建议补光、三脚架或焦点堆栈",
        },
        "warnings": [
            "微距景深极浅，开大光圈会导致主体大部分不清晰",
            "光圈过小可能衍射，不能无脑使用 f/22 / f/32",
            "近距离拍摄时轻微前后移动都会导致脱焦",
        ],
    },
    "astro": {
        "name": "星空 / 银河摄影",
        "recommended_range": {
            "aperture": "f/1.4 ~ f/2.8，通常尽量开大",
            "shutter_speed": "10s ~ 25s，视焦距和星点拖线而定",
            "iso": "1600 ~ 6400，常见起点 3200 / 4000",
            "white_balance": "3500K ~ 4500K，常用约 4000K",
            "focus": "手动对焦到星点 / 无限远附近精确微调",
            "file_format": "RAW 更利于后期",
            "support": "必须三脚架",
        },
        "warnings": [
            "快门过长会出现星点拖线",
            "自动对焦在星空下通常不可靠",
            "ISO 不是越低越好，过低可能星空信号不足",
        ],
    },
    "backlit_scene": {
        "name": "逆光人像",
        "recommended_range": {
            "aperture": "f/1.8 ~ f/4",
            "shutter_speed": ">= 1/200s，视光线和焦距调整",
            "iso": "100 ~ 800",
            "exposure_compensation": "+0.3EV ~ +1.3EV 提亮人脸；剪影则使用负补偿",
            "metering": "点测光 / 人脸优先 / 中央重点",
            "focus": "人眼识别 AF",
            "support": "反光板、补光灯、闪光灯",
        },
        "warnings": [
            "如果按背景曝光，人物可能变黑",
            "如果按人脸曝光，背景可能过曝",
            "用户想拍剪影时，应使用负补偿或按天空曝光",
        ],
    },
    "snow_scene": {
        "name": "雪景 / 沙滩 / 大面积白色场景",
        "recommended_range": {
            "iso": "100 ~ 400",
            "exposure_compensation": "+0.7EV ~ +2EV",
            "white_balance": "Daylight / Cloudy，雪景可避免偏蓝",
            "metering": "评价测光 + 正补偿",
        },
        "warnings": [
            "相机测光容易把雪或白沙拍成灰色",
            "正补偿过度会导致高光溢出，应结合直方图",
        ],
    },
    "live_performance": {
        "name": "舞台 / 演唱会",
        "recommended_range": {
            "aperture": "f/1.8 ~ f/2.8",
            "shutter_speed": "静态 >= 1/125s；动作 >= 1/250s ~ 1/500s",
            "iso": "1600 ~ 6400",
            "white_balance": "Auto 或固定色温，保留舞台灯效果",
            "exposure_compensation": "-0.3EV ~ -1EV",
            "metering": "点测光 / 中央重点",
            "focus": "AF-C / 单点或人脸识别",
        },
        "warnings": [
            "舞台背景暗、灯光强，相机容易误判曝光",
            "保护高光很重要，脸部和灯光容易过曝",
            "舞台灯色彩本身是氛围，不一定要完全校正白平衡",
        ],
    },
    "traffic_trails": {
        "name": "车流光轨 / 城市夜景",
        "recommended_range": {
            "aperture": "f/8 ~ f/11",
            "shutter_speed": "5s ~ 30s",
            "iso": "100 ~ 400",
            "white_balance": "3000K ~ 5000K，按氛围调整",
            "exposure_compensation": "-0.3EV ~ -1EV",
            "support": "三脚架",
        },
        "warnings": [
            "必须稳定支撑，否则建筑和背景会糊",
            "灯牌和车灯容易过曝，应检查高光",
            "快门过长可能导致车灯过密、画面混乱",
        ],
    },
    "moving_water": {
        "name": "流水慢门",
        "recommended_range": {
            "aperture": "f/8 ~ f/16",
            "shutter_speed": "1/4s ~ 2s，海浪雾化可 1s ~ 10s",
            "iso": "100",
            "white_balance": "Daylight / Auto",
            "support": "三脚架，白天通常需要 ND 滤镜",
        },
        "warnings": [
            "慢门手持容易导致整个画面模糊",
            "白天慢门通常需要 ND 滤镜降低进光",
        ],
    },
}


FALLBACK_PRESETS: dict[str, dict[str, str]] = {
    "general": {
        "aperture": "f/5.6 ~ f/8",
        "shutter_speed": "约 1/250s，或按安全快门调整",
        "iso": "100 ~ 400",
        "white_balance": "Auto",
        "focus": "单点 AF / 自动区域 AF",
    },
    "portrait": {
        "aperture": "f/2.8 ~ f/4",
        "shutter_speed": ">= 1/125s",
        "iso": "Auto，上限可设 1600 / 3200",
        "white_balance": "Auto / Daylight",
        "focus": "人眼识别 AF / 单点 AF",
    },
}


def get_scene_preset(key: str) -> ScenePreset | None:
    return SCENE_PRESETS.get(key)

