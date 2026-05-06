#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将已清洗的摄影规则聚合为可直接写入 Milvus 的主库 knowledge blocks，
并筛选未进入主库但仍有检索价值的辅助库规则。

输入：photography_knowledge_cleaned.jsonl
输出：
- photography_knowledge_main.jsonl        # 主库 knowledge blocks
- photography_knowledge_auxiliary.jsonl   # 辅助库 rules
- data/merge_knowledge_report.json        # 处理报告
- data/merge_knowledge_failed.json        # 失败任务包日志
- data/merge_knowledge_unused.json        # 未入库 cleaned rules 日志
- data/merge_knowledge_progress.json      # 断点续跑进度

说明：
1. 分块主要依赖结构化字段，而不是重新理解 content。
2. content 只用于候选加分、质量排序和辅助判断。
3. 同一条 cleaned rule 可以被分配到多个任务包。
4. 每个任务包会先做组内评分，只把 top N 候选送入大模型，避免上下文过长。
5. 大模型只负责把每个任务包的候选 cleaned rules 聚合成完整知识块。
6. 每个任务包成功后会立即追加写入主库，并更新断点续跑进度。
7. block id、source 聚合、字段合法性校验由代码负责。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import requests


DEFAULT_INPUT_FILE = Path("photography_knowledge_cleaned.jsonl")
DEFAULT_CORE_OUTPUT_FILE = Path("photography_knowledge_main.jsonl")
DEFAULT_AUX_OUTPUT_FILE = Path("photography_knowledge_auxiliary.jsonl")
DEFAULT_REPORT_FILE = Path("data/merge_knowledge_report.json")
DEFAULT_FAILED_FILE = Path("data/merge_knowledge_failed.json")
DEFAULT_UNUSED_FILE = Path("data/merge_knowledge_unused.json")
DEFAULT_PROGRESS_FILE = Path("data/merge_knowledge_progress.json")
DEFAULT_MODEL = "qwen3.6-flash-2026-04-16"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


VALID_CATEGORIES = {"scene", "effect", "parameter", "troubleshooting"}
VALID_DIFFICULTIES = {"beginner", "intermediate", "advanced"}
VALID_PARAMETER_TYPES = {
    "aperture",
    "shutter_speed",
    "iso",
    "white_balance",
    "exposure_compensation",
    "focus",
    "metering",
    "flash",
    "focal_length",
    "dynamic_range",
    "tripod",
    "film_simulation",
    "picture_style",
    "color_profile",
    "contrast",
    "saturation",
    "sharpness",
}
VALID_LIBRARY_TIERS = {"core", "auxiliary"}

# 入库前标签规范化：把前序 LLM 可能生成的近义标签收敛到较稳定的集合。
SCENE_TYPE_MAP = {
    "backlight": "backlit_scene",
    "low_light": "low_light",
    "night": "night_scene",
    "food": "food_photography",
    "portrait": "portrait",
    "indoor": "indoor_portrait",
}

LIGHTING_MAP = {
    "night": "low_light",
    "natural_light": "daylight",
    "mixed_lighting": "mixed_light",
    "tungsten_light": "warm_light",
    "low_light": "low_light",
    "backlight": "backlight",
    "side_light": "side_light",
    "unknown": "unknown",
}

EFFECT_TYPE_MAP = {
    "sharp_focus": "clear_subject",
    "sharp_subject": "clear_subject",
    "accurate_exposure": "correct_exposure",
    "balanced_exposure": "correct_exposure",
    "subject_exposure": "correct_exposure",
    "texture_detail": "detail_texture",
    "texture_enhancement": "detail_texture",
    "depth_of_field": "background_blur",
    "depth_of_field_control": "background_blur",
    "subject_isolation": "background_blur",
    "high_contrast": "cinematic",
    "motion_freeze": "freeze_motion",
    "prevent_motion_blur": "freeze_motion",
    "long_exposure": "motion_blur",
    "light_trail": "motion_blur",
    "light_trails": "motion_blur",
    "sharp_image": "clear_subject",
    "sharpness": "clear_subject",
    "accurate_focus": "clear_subject",
    "focus_accuracy": "clear_subject",
    "focus_stability": "clear_subject",
    "deep_depth_of_field": "sharp_landscape",
    "detail_retention": "detail_texture",
    "texture_preservation": "detail_texture",
    "face_exposure": "correct_exposure",
    "exposure_control": "correct_exposure",
    "shadow_fill": "correct_exposure",
    "shadow_detail": "correct_exposure",
    "dynamic_range_optimization": "protect_highlights",
    "background_darkening": "cinematic",
    "creative_tone": "cinematic",
}

CORE_EFFECT_TYPES = {
    "background_blur",
    "cinematic",
    "freeze_motion",
    "motion_blur",
    "sharp_landscape",
    "natural_skin_tone",
    "low_noise",
    "protect_highlights",
    "accurate_color",
    "clear_subject",
    "correct_exposure",
    "detail_texture",
}

RISK_WORDS = [
    "避免", "防止", "导致", "注意", "风险", "噪点", "模糊", "过曝", "欠曝",
    "偏色", "失焦", "抖动", "重影", "高光", "暗部", "权衡", "限制",
]

VALUE_WORDS = [
    "光圈", "快门", "ISO", "白平衡", "曝光补偿", "测光", "对焦", "闪光灯",
    "三脚架", "焦距", "手持", "长曝光", "安全快门", "肤色", "虚化", "噪点",
]

NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")

# 任务包配置：第一版覆盖阶段一的核心展示场景和通用参数主题。
# 这里使用权重，不是硬匹配。分数越高，越适合进入该任务包。
MERGE_PROFILES: dict[str, dict[str, dict[str, int]]] = {
    "night_portrait": {
        "scene_type": {"night_portrait": 10, "portrait": 6, "night_scene": 6, "low_light": 5, "general": 1},
        "subject": {"person": 4, "portrait": 4, "general": 1},
        "lighting": {"low_light": 5, "night": 4, "neon_light": 4, "mixed_light": 3, "backlight": 2},
        "effect_type": {"background_blur": 5, "cinematic": 4, "natural_skin_tone": 4, "low_noise": 3, "protect_highlights": 3, "clear_subject": 3, "correct_exposure": 3},
        "parameter_type": {"aperture": 4, "shutter_speed": 4, "iso": 4, "white_balance": 3, "exposure_compensation": 3, "focus": 3, "flash": 2, "tripod": 1, "focal_length": 2},
    },
    "daytime_portrait": {
        "scene_type": {"daytime_portrait": 10, "outdoor_portrait": 8, "portrait": 6, "backlit_scene": 4, "general": 1},
        "subject": {"person": 4, "portrait": 4, "general": 1},
        "lighting": {"daylight": 4, "backlight": 4, "side_light": 3, "unknown": 0},
        "effect_type": {"background_blur": 5, "natural_skin_tone": 5, "clear_subject": 3, "protect_highlights": 3, "cinematic": 2, "correct_exposure": 3},
        "parameter_type": {"aperture": 4, "focal_length": 3, "focus": 4, "exposure_compensation": 3, "metering": 3, "white_balance": 2, "flash": 2},
    },
    "indoor_portrait": {
        "scene_type": {"indoor_portrait": 10, "portrait": 6, "indoor": 5, "general": 1},
        "subject": {"person": 4, "portrait": 4, "general": 1},
        "lighting": {"mixed_light": 5, "warm_light": 4, "low_light": 4, "unknown": 0},
        "effect_type": {"natural_skin_tone": 5, "accurate_color": 4, "background_blur": 4, "clear_subject": 3, "low_noise": 3},
        "parameter_type": {"white_balance": 4, "aperture": 4, "iso": 3, "shutter_speed": 3, "focus": 3, "flash": 3, "focal_length": 2},
    },
    "landscape": {
        "scene_type": {"landscape": 10, "night_scene": 3, "general": 1},
        "subject": {"landscape": 4, "general": 1},
        "lighting": {"daylight": 3, "low_light": 2, "unknown": 0},
        "effect_type": {"sharp_landscape": 6, "motion_blur": 3, "low_noise": 3, "accurate_color": 3, "protect_highlights": 2},
        "parameter_type": {"aperture": 5, "shutter_speed": 4, "iso": 4, "tripod": 4, "focal_length": 3, "white_balance": 2, "metering": 2, "dynamic_range": 2},
    },
    "night_scene": {
        "scene_type": {"night_scene": 10, "low_light": 6, "landscape": 3, "general": 1},
        "subject": {"traffic": 4, "light_trail": 4, "landscape": 3, "general": 1},
        "lighting": {"low_light": 5, "night": 5, "unknown": 0},
        "effect_type": {"motion_blur": 5, "low_noise": 5, "sharp_landscape": 4, "protect_highlights": 2, "correct_exposure": 3},
        "parameter_type": {"shutter_speed": 5, "tripod": 5, "iso": 4, "aperture": 4, "focus": 3, "flash": 2, "dynamic_range": 2},
    },
    "sports": {
        "scene_type": {"sports": 10, "pet": 3, "general": 1},
        "subject_motion": {"fast_motion": 6, "slow_motion": 2},
        "effect_type": {"freeze_motion": 6, "clear_subject": 4, "low_noise": 2, "motion_blur": 2},
        "parameter_type": {"shutter_speed": 6, "focus": 5, "iso": 4, "aperture": 3, "flash": 2, "tripod": 1},
    },
    "pet": {
        "scene_type": {"pet": 10, "sports": 3, "portrait": 2, "general": 1},
        "subject": {"pet": 5, "animal": 4, "general": 1},
        "subject_motion": {"fast_motion": 5, "slow_motion": 3, "static": 1},
        "effect_type": {"freeze_motion": 5, "background_blur": 4, "clear_subject": 3},
        "parameter_type": {"shutter_speed": 5, "focus": 5, "aperture": 3, "focal_length": 3, "iso": 2},
    },
    "macro": {
        "scene_type": {"macro": 10, "food_photography": 2, "general": 1},
        "effect_type": {"detail_texture": 5, "background_blur": 4, "clear_subject": 4, "sharp_landscape": 2},
        "parameter_type": {"focus": 6, "aperture": 5, "focal_length": 4, "flash": 2, "tripod": 2},
    },
    "food_photography": {
        "scene_type": {"food_photography": 10, "macro": 2, "general": 1},
        "subject": {"food": 6, "general": 1},
        "lighting": {"warm_light": 4, "backlight": 5, "mixed_light": 3, "unknown": 0},
        "effect_type": {"accurate_color": 5, "detail_texture": 5, "correct_exposure": 4, "background_blur": 2},
        "parameter_type": {"white_balance": 5, "exposure_compensation": 4, "metering": 4, "focus": 3, "focal_length": 3, "aperture": 2},
    },
    "street": {
        "scene_type": {"street": 10, "portrait": 2, "night_scene": 2, "general": 1},
        "effect_type": {"background_blur": 3, "cinematic": 4, "clear_subject": 3, "protect_highlights": 2},
        "parameter_type": {"focal_length": 4, "aperture": 3, "shutter_speed": 3, "iso": 3, "focus": 3, "exposure_compensation": 2},
    },
    "aperture_depth_of_field": {
        "scene_type": {"general": 2, "portrait": 4, "landscape": 4, "macro": 3, "pet": 2, "food_photography": 2},
        "effect_type": {"background_blur": 6, "sharp_landscape": 4, "clear_subject": 2},
        "parameter_type": {"aperture": 8, "focal_length": 2, "focus": 2},
    },
    "shutter_motion": {
        "scene_type": {"general": 2, "sports": 5, "night_scene": 3, "landscape": 3, "pet": 4},
        "effect_type": {"freeze_motion": 6, "motion_blur": 6, "clear_subject": 2},
        "parameter_type": {"shutter_speed": 8, "tripod": 3, "iso": 2},
    },
    "iso_noise": {
        "scene_type": {"general": 2, "night_scene": 4, "sports": 3, "landscape": 2},
        "lighting": {"low_light": 4, "unknown": 0},
        "effect_type": {"low_noise": 6, "freeze_motion": 2, "correct_exposure": 2},
        "parameter_type": {"iso": 8, "shutter_speed": 3, "tripod": 2, "aperture": 2},
    },
    "white_balance_color": {
        "scene_type": {"general": 2, "food_photography": 4, "indoor_portrait": 4, "landscape": 3, "night_portrait": 3},
        "lighting": {"warm_light": 4, "mixed_light": 4, "low_light": 2, "daylight": 1},
        "effect_type": {"accurate_color": 7, "natural_skin_tone": 5, "cinematic": 2},
        "parameter_type": {"white_balance": 8, "exposure_compensation": 1},
    },
    "exposure_metering": {
        "scene_type": {"general": 2, "backlit_scene": 5, "food_photography": 3, "portrait": 3, "high_contrast": 5},
        "lighting": {"backlight": 5, "side_light": 3, "unknown": 0},
        "effect_type": {"protect_highlights": 6, "correct_exposure": 6, "natural_skin_tone": 2, "cinematic": 2},
        "parameter_type": {"exposure_compensation": 8, "metering": 7, "dynamic_range": 2},
    },
    "focus_subject_clarity": {
        "scene_type": {"general": 2, "portrait": 4, "sports": 4, "macro": 4, "pet": 4, "night_scene": 3},
        "subject_motion": {"static": 2, "fast_motion": 4, "unknown": 0},
        "effect_type": {"clear_subject": 6, "sharp_landscape": 2, "freeze_motion": 2},
        "parameter_type": {"focus": 8, "shutter_speed": 2, "aperture": 1},
    },
    "backlit_scene": {
        "scene_type": {"backlit_scene": 10, "backlight_portrait": 8, "portrait": 4, "landscape": 3, "general": 1},
        "lighting": {"backlight": 6, "side_light": 2, "daylight": 1},
        "effect_type": {"protect_highlights": 6, "correct_exposure": 5, "natural_skin_tone": 3, "cinematic": 3, "silhouette": 3},
        "parameter_type": {"exposure_compensation": 6, "metering": 5, "dynamic_range": 4, "flash": 3, "iso": 2},
    },
    "high_contrast_scene": {
        "scene_type": {"high_contrast": 10, "backlit_scene": 5, "landscape": 3, "street": 2, "general": 1},
        "lighting": {"backlight": 4, "side_light": 3, "daylight": 1},
        "effect_type": {"protect_highlights": 7, "correct_exposure": 5, "cinematic": 4, "low_noise": 2},
        "parameter_type": {"dynamic_range": 6, "exposure_compensation": 5, "metering": 5, "iso": 2, "film_simulation": 2},
    },
    "moving_water": {
        "scene_type": {"moving_water": 10, "landscape": 4, "night_scene": 2, "general": 1},
        "subject": {"waterfall": 5, "river": 4, "landscape": 2, "general": 1},
        "effect_type": {"motion_blur": 7, "sharp_landscape": 4, "low_noise": 3, "protect_highlights": 2},
        "parameter_type": {"shutter_speed": 7, "tripod": 6, "aperture": 4, "iso": 4, "focus": 2},
    },
    "fireworks": {
        "scene_type": {"fireworks": 10, "night_scene": 5, "low_light": 3, "general": 1},
        "lighting": {"low_light": 5, "night": 5, "unknown": 0},
        "effect_type": {"motion_blur": 5, "sharp_landscape": 4, "protect_highlights": 4, "low_noise": 3},
        "parameter_type": {"shutter_speed": 7, "tripod": 6, "iso": 4, "aperture": 4, "focus": 3},
    },
    "performance_stage": {
        "scene_type": {"live_performance": 10, "stage_performance": 10, "colored_lighting": 6, "low_light": 4, "portrait": 2, "general": 1},
        "subject": {"person": 4, "portrait": 3, "general": 1},
        "subject_motion": {"fast_motion": 4, "slow_motion": 2, "static": 1},
        "lighting": {"low_light": 5, "mixed_light": 4, "warm_light": 3, "unknown": 0},
        "effect_type": {"freeze_motion": 5, "cinematic": 4, "accurate_color": 3, "low_noise": 3, "protect_highlights": 3, "clear_subject": 3},
        "parameter_type": {"shutter_speed": 5, "iso": 5, "white_balance": 4, "focus": 4, "aperture": 3, "exposure_compensation": 2},
    },
    "architecture": {
        "scene_type": {"architecture": 10, "landscape": 3, "street": 3, "general": 1},
        "subject": {"architecture": 6, "building": 5, "landscape": 2, "general": 1},
        "effect_type": {"sharp_landscape": 5, "correct_exposure": 4, "protect_highlights": 3, "accurate_color": 2},
        "parameter_type": {"aperture": 5, "focal_length": 5, "tripod": 4, "focus": 4, "metering": 3, "dynamic_range": 2},
    },
    "sunrise_sunset": {
        "scene_type": {"sunrise_sunset": 10, "landscape": 5, "night_scene": 2, "general": 1},
        "lighting": {"warm_light": 5, "backlight": 4, "low_light": 3, "daylight": 1},
        "effect_type": {"protect_highlights": 6, "accurate_color": 4, "cinematic": 4, "sharp_landscape": 3, "correct_exposure": 3},
        "parameter_type": {"white_balance": 5, "exposure_compensation": 5, "metering": 4, "dynamic_range": 4, "tripod": 3, "aperture": 3},
    },
    "wildlife": {
        "scene_type": {"wildlife": 10, "sports": 4, "pet": 3, "general": 1},
        "subject": {"animal": 5, "pet": 3, "bird": 5, "general": 1},
        "subject_motion": {"fast_motion": 5, "slow_motion": 2, "static": 1},
        "effect_type": {"freeze_motion": 6, "clear_subject": 5, "background_blur": 3, "low_noise": 2},
        "parameter_type": {"shutter_speed": 6, "focus": 6, "focal_length": 5, "iso": 4, "aperture": 3},
    },
    "indoor_sports": {
        "scene_type": {"indoor_sports": 10, "sports": 7, "low_light": 3, "general": 1},
        "subject_motion": {"fast_motion": 6, "slow_motion": 2},
        "lighting": {"low_light": 4, "mixed_light": 3, "unknown": 0},
        "effect_type": {"freeze_motion": 7, "clear_subject": 4, "low_noise": 4, "correct_exposure": 2},
        "parameter_type": {"shutter_speed": 7, "focus": 6, "iso": 5, "aperture": 4, "white_balance": 2},
    },
    "studio_portrait": {
        "scene_type": {"studio_portrait": 10, "portrait": 6, "indoor_portrait": 4, "general": 1},
        "subject": {"person": 5, "portrait": 5, "general": 1},
        "lighting": {"mixed_light": 3, "warm_light": 2, "unknown": 0},
        "effect_type": {"natural_skin_tone": 6, "clear_subject": 4, "background_blur": 3, "accurate_color": 3, "correct_exposure": 3},
        "parameter_type": {"aperture": 5, "focus": 5, "flash": 5, "white_balance": 4, "focal_length": 3, "iso": 2},
    },
    "low_light_handheld": {
        "scene_type": {"low_light": 10, "night_scene": 4, "indoor_portrait": 3, "street": 2, "general": 1},
        "lighting": {"low_light": 6, "night": 5, "mixed_light": 3, "unknown": 0},
        "effect_type": {"low_noise": 6, "clear_subject": 4, "correct_exposure": 4, "freeze_motion": 2},
        "parameter_type": {"iso": 6, "shutter_speed": 6, "aperture": 5, "focus": 3, "tripod": 2, "flash": 2},
    },
    "aviation": {
        "scene_type": {"aviation": 10, "sports": 4, "general": 1},
        "subject_motion": {"fast_motion": 6, "slow_motion": 2},
        "effect_type": {"freeze_motion": 6, "motion_blur": 4, "clear_subject": 4, "sharp_landscape": 2},
        "parameter_type": {"shutter_speed": 7, "focus": 5, "focal_length": 5, "iso": 3, "aperture": 3},
    },
    "time_lapse": {
        "scene_type": {"time_lapse": 10, "night_scene": 4, "landscape": 4, "general": 1},
        "effect_type": {"motion_blur": 5, "sharp_landscape": 4, "low_noise": 3, "correct_exposure": 3},
        "parameter_type": {"shutter_speed": 6, "tripod": 6, "iso": 4, "aperture": 4, "focus": 3, "white_balance": 2},
    },
    "color_style_film_simulation": {
        "scene_type": {"general": 2, "street": 4, "portrait": 3, "landscape": 3, "food_photography": 2},
        "lighting": {"daylight": 2, "warm_light": 2, "mixed_light": 2, "low_light": 1},
        "effect_type": {"accurate_color": 6, "cinematic": 5, "natural_skin_tone": 3, "protect_highlights": 2},
        "parameter_type": {"film_simulation": 8, "picture_style": 7, "color_profile": 7, "white_balance": 4, "contrast": 3, "saturation": 3, "sharpness": 2},
    },
}


MERGE_SYSTEM_PROMPT = """
你是一名摄影参数调节知识库编辑。

你将收到一组已经清洗过的摄影规则，它们来自相近的拍摄场景、目标效果或参数主题。
你的任务是将它们合并为适合进入向量数据库的 canonical knowledge blocks。
这些 blocks 将用于 RAG 系统根据用户输入生成相机参数建议。

重要原则：
1. 只能使用输入规则中明确支持的信息。
2. 可以合并同义表达，但不要添加输入中没有依据的具体数值。
3. 如果输入中只有方向性建议，例如“大光圈”“提高 ISO”“较快快门”，不要擅自改成具体数值范围。
4. 如果输入中已有具体数值，例如 f/8、1/1000 秒、ISO 100、-2/3EV，可以保留。
5. 每个 knowledge block 尽量采用“场景/目标 → 参数建议 → 原因/风险”的表达方式。
6. 每个 block 的 content 控制在 80 到 220 个中文字符。
7. 每个 block 聚焦一个核心主题，不要把无关主题混在一起。
8. 输出内容要适合 RAG 检索和最终回答生成。
9. 输入中的 merge_total_score 表示候选规则对当前任务包的相关性和质量，优先使用高分规则，但不要把它写进 content。
10. 纯参数规则可以被合并到具体场景 block 中，但必须服务于该场景的调参目标。
11. 必须保留 source_ids，记录该知识块由哪些输入规则合并而来。
12. subject、subject_motion、lighting 如果无法明确判断，可以输出 general 或 unknown。
13. 不要输出 Markdown，不要输出解释，只输出 JSON。

输出格式固定为：
{
  "knowledge_blocks": [
    {
      "category": "",
      "scene_type": "",
      "subject": "",
      "subject_motion": "",
      "lighting": "",
      "effect_type": [],
      "parameter_type": [],
      "difficulty": "",
      "content": "",
      "source_ids": []
    }
  ]
}
""".strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="聚合已清洗摄影规则，生成可入 Milvus 的主库和辅助库文件。")
    parser.add_argument("--input-file", default=str(DEFAULT_INPUT_FILE), help="已清洗规则 JSONL 输入文件。")
    parser.add_argument("--core-output-file", default=str(DEFAULT_CORE_OUTPUT_FILE), help="主库 knowledge blocks 输出文件。")
    parser.add_argument("--aux-output-file", default=str(DEFAULT_AUX_OUTPUT_FILE), help="辅助库 rules 输出文件。")
    parser.add_argument("--report-file", default=str(DEFAULT_REPORT_FILE), help="统计报告 JSON 文件。")
    parser.add_argument("--failed-file", default=str(DEFAULT_FAILED_FILE), help="聚合失败日志 JSON 文件。")
    parser.add_argument("--unused-file", default=str(DEFAULT_UNUSED_FILE), help="未入库 cleaned rules 日志 JSON 文件。")
    parser.add_argument("--progress-file", default=str(DEFAULT_PROGRESS_FILE), help="断点续跑进度 JSON 文件。")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="用于聚合的大模型名称。")
    parser.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL)), help="OpenAI 兼容接口 Base URL，默认读取 LLM_BASE_URL 或 OPENAI_BASE_URL。")
    parser.add_argument("--api-key", default=os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", "")), help="API Key，默认读取 LLM_API_KEY 或 OPENAI_API_KEY。")
    parser.add_argument("--temperature", type=float, default=0.1, help="模型温度。")
    parser.add_argument("--request-timeout", type=int, default=180, help="请求超时时间。")
    parser.add_argument("--max-retries", type=int, default=3, help="每个任务包最大重试次数。")
    parser.add_argument("--retry-wait", type=float, default=4.0, help="重试等待秒数。")
    parser.add_argument("--sleep", type=float, default=1.0, help="任务包之间等待秒数。")
    parser.add_argument("--min-score", type=int, default=8, help="进入任务包候选的最低相关性分数。")
    parser.add_argument("--top-n", type=int, default=15, help="每个任务包最多送入模型的 cleaned rules 数量。")
    parser.add_argument("--max-blocks-per-profile", type=int, default=3, help="每个任务包最多保留 block 数。")
    parser.add_argument("--profiles", default="", help="只运行指定任务包，逗号分隔，例如 night_portrait,landscape。为空则运行全部。")
    parser.add_argument("--max-groups", type=int, default=0, help="最多处理多少个任务包，0 表示全部。")
    parser.add_argument("--dry-run", action="store_true", help="只打印报告，不写正式输出文件。")
    parser.add_argument("--restart", action="store_true", help="忽略已有进度，从头重建主库、辅助库和进度文件。")
    parser.add_argument("--overwrite", action="store_true", help="兼容旧参数；等价于 --restart。")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSONL 解析失败: {path}:{line_no}: {exc}") from exc
        if isinstance(value, dict):
            records.append(value)
    return records


def normalize_slug(value: Any, default: str = "general") -> str:
    if value is None:
        return default
    text = str(value).strip().lower().replace("-", "_")
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^a-z0-9_]", "", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or default


def normalize_string(value: Any, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def normalize_list(value: Any) -> list[str]:
    items = value if isinstance(value, list) else ([] if value is None else [value])
    results: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = normalize_slug(item, default="")
        if not text or text in seen:
            continue
        seen.add(text)
        results.append(text)
    return results


def normalize_effects(effects: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for effect in effects:
        mapped = EFFECT_TYPE_MAP.get(effect, effect)
        if mapped and mapped not in seen:
            seen.add(mapped)
            normalized.append(mapped)
    return normalized


def normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    scene_type = normalize_slug(record.get("scene_type"), "general")
    scene_type = SCENE_TYPE_MAP.get(scene_type, scene_type)

    lighting = normalize_slug(record.get("lighting"), "unknown")
    lighting = LIGHTING_MAP.get(lighting, lighting)

    category = normalize_slug(record.get("category"), "parameter")
    if category not in VALID_CATEGORIES:
        category = "parameter"

    difficulty = normalize_slug(record.get("difficulty"), "beginner")
    if difficulty not in VALID_DIFFICULTIES:
        difficulty = "beginner"

    parameter_type = [p for p in normalize_list(record.get("parameter_type")) if p in VALID_PARAMETER_TYPES]
    effect_type = normalize_effects(normalize_list(record.get("effect_type")))

    return {
        "id": normalize_string(record.get("id"), default=normalize_string(record.get("raw_id"))),
        "category": category,
        "scene_type": scene_type,
        "subject": normalize_slug(record.get("subject"), "general"),
        "subject_motion": normalize_slug(record.get("subject_motion"), "unknown"),
        "lighting": lighting,
        "effect_type": effect_type,
        "parameter_type": parameter_type,
        "difficulty": difficulty,
        "content": re.sub(r"\s+", " ", normalize_string(record.get("content"))),
        "source_name": normalize_string(record.get("source_name")),
        "source_title": normalize_string(record.get("source_title")),
        "source_url": normalize_string(record.get("source_url")),
        "source_level": normalize_slug(record.get("source_level"), "unknown"),
        "page_file": normalize_string(record.get("page_file")),
        "raw_id": normalize_string(record.get("raw_id"), default=normalize_string(record.get("id"))),
        "cleaned_at": normalize_string(record.get("cleaned_at")),
    }


def validate_cleaned_record(record: dict[str, Any]) -> tuple[bool, str]:
    if not record.get("id"):
        return False, "缺少 id"
    if not record.get("content") or len(record["content"]) < 20:
        return False, "content 缺失或过短"
    if record.get("category") not in VALID_CATEGORIES:
        return False, "category 非法"
    if not isinstance(record.get("effect_type"), list):
        return False, "effect_type 不是数组"
    if not isinstance(record.get("parameter_type"), list):
        return False, "parameter_type 不是数组"
    if not record.get("parameter_type") and not record.get("effect_type") and record.get("scene_type") == "general":
        return False, "缺少参数、效果和明确场景标签"
    return True, ""


def normalize_text_for_dedup(text: str) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"\s+", "", text)
    text = text.replace("，", ",").replace("。", ".").replace("；", ";")
    return text


def score_record_for_profile(record: dict[str, Any], profile: dict[str, dict[str, int]]) -> int:
    score = 0
    for field in ["scene_type", "subject", "subject_motion", "lighting"]:
        score += profile.get(field, {}).get(record.get(field, ""), 0)
    for effect in record.get("effect_type", []):
        score += profile.get("effect_type", {}).get(effect, 0)
    for parameter in record.get("parameter_type", []):
        score += profile.get("parameter_type", {}).get(parameter, 0)
    return score


def quality_bonus(record: dict[str, Any]) -> int:
    content = record.get("content", "")
    score = 0
    if NUMBER_PATTERN.search(content):
        score += 2
    if any(word in content for word in RISK_WORDS):
        score += 2
    if any(word in content for word in VALUE_WORDS):
        score += 1
    if record.get("source_level") == "official":
        score += 1
    if record.get("scene_type") != "general":
        score += 1
    if 40 <= len(content) <= 220:
        score += 1
    return score


def score_candidate(record: dict[str, Any], profile: dict[str, dict[str, int]]) -> dict[str, Any]:
    relevance = score_record_for_profile(record, profile)
    bonus = quality_bonus(record)
    return {
        "relevance_score": relevance,
        "quality_bonus": bonus,
        "total_score": relevance + bonus,
    }


def select_candidates(
    records: list[dict[str, Any]],
    profile: dict[str, dict[str, int]],
    min_score: int,
    top_n: int,
) -> list[dict[str, Any]]:
    scored: list[tuple[int, int, dict[str, Any]]] = []
    seen_content: set[str] = set()
    for record in records:
        normalized_content = normalize_text_for_dedup(record.get("content", ""))
        if normalized_content in seen_content:
            continue
        seen_content.add(normalized_content)
        relevance = score_record_for_profile(record, profile)
        if relevance < min_score:
            continue
        total_score = relevance + quality_bonus(record)
        scored.append((total_score, relevance, record))
    scored.sort(key=lambda item: (item[0], item[1], item[2].get("source_level") == "official"), reverse=True)
    selected: list[dict[str, Any]] = []
    for total_score, relevance, record in scored[:top_n]:
        enriched = dict(record)
        enriched["merge_relevance_score"] = relevance
        enriched["merge_quality_bonus"] = total_score - relevance
        enriched["merge_total_score"] = total_score
        selected.append(enriched)
    return selected


def build_session(api_key: str) -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "Connection": "close",
    })
    return session


def build_user_prompt(profile_name: str, candidates: list[dict[str, Any]], max_blocks: int) -> str:
    payload = []
    for record in candidates:
        payload.append({
            "id": record.get("id"),
            "category": record.get("category"),
            "scene_type": record.get("scene_type"),
            "subject": record.get("subject"),
            "subject_motion": record.get("subject_motion"),
            "lighting": record.get("lighting"),
            "effect_type": record.get("effect_type"),
            "parameter_type": record.get("parameter_type"),
            "difficulty": record.get("difficulty"),
            "content": record.get("content"),
            "source_name": record.get("source_name"),
            "source_title": record.get("source_title"),
            "source_level": record.get("source_level"),
            "merge_total_score": record.get("merge_total_score"),
        })
    return (
        f"当前任务包名称：{profile_name}\n"
        f"请基于以下 cleaned rules 合并生成 1 到 {max_blocks} 条 knowledge blocks。\n"
        "每条 block 的 source_ids 必须来自输入 cleaned rules 的 id。\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def call_merge_model(
    session: requests.Session,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    timeout: int,
) -> str:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    response = session.post(endpoint, json=payload, timeout=(30, timeout))
    if response.status_code >= 400:
        # DashScope 在模型名不存在、接口路径不匹配或账号无权限时都可能返回 4xx。
        # 这里保留响应正文，方便判断到底是 endpoint、model 还是鉴权问题。
        error_body = response.text.strip()
        if len(error_body) > 800:
            error_body = error_body[:800] + "..."
        raise RuntimeError(
            f"模型接口请求失败: HTTP {response.status_code}; "
            f"endpoint={endpoint}; model={model}; response={error_body}"
        )
    data = response.json()
    return data["choices"][0]["message"]["content"]


def call_merge_model_with_retry(args: argparse.Namespace, user_prompt: str) -> str:
    last_error: Exception | None = None
    for attempt in range(1, max(1, args.max_retries) + 1):
        session = build_session(args.api_key)
        try:
            return call_merge_model(
                session=session,
                base_url=args.base_url,
                model=args.model,
                system_prompt=MERGE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=args.temperature,
                timeout=args.request_timeout,
            )
        except Exception as exc:
            last_error = exc
            if attempt >= max(1, args.max_retries):
                break
            print(f"聚合失败，准备重试 ({attempt}/{args.max_retries})：{exc}")
            time.sleep(max(0, args.retry_wait))
        finally:
            try:
                session.close()
            except Exception:
                pass
    if last_error:
        raise last_error
    raise RuntimeError("聚合模型调用失败")


def strip_code_fence(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_blocks(response_text: str) -> list[dict[str, Any]]:
    parsed = json.loads(strip_code_fence(response_text))
    if not isinstance(parsed, dict) or not isinstance(parsed.get("knowledge_blocks"), list):
        raise ValueError(f"模型返回结构不符合预期: {response_text[:500]}")
    return [item for item in parsed["knowledge_blocks"] if isinstance(item, dict)]


def pick_common_value(
    records: list[dict[str, Any]],
    field: str,
    default: str,
    ignored_values: set[str] | None = None,
) -> str:
    """从来源规则中选出最常见的标量字段值，用于补齐模型漏填的场景元数据。"""
    ignored_values = ignored_values or set()
    counter: Counter[str] = Counter()
    for record in records:
        value = normalize_slug(record.get(field), "")
        if not value or value in ignored_values:
            continue
        counter[value] += 1
    return counter.most_common(1)[0][0] if counter else default


def union_list_values(records: list[dict[str, Any]], field: str) -> list[str]:
    """合并来源规则中的数组字段，并保持首次出现顺序，避免主库块缺少参数或效果标签。"""
    values: list[str] = []
    seen: set[str] = set()
    for record in records:
        for item in record.get(field, []):
            value = normalize_slug(item, "")
            if value and value not in seen:
                seen.add(value)
                values.append(value)
    return values


def normalize_block(
    raw_block: dict[str, Any],
    profile_name: str,
    sequence: int,
    candidate_index: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, str]:
    content = re.sub(r"\s+", " ", normalize_string(raw_block.get("content")))
    if len(content) < 40:
        return None, "block content 过短"

    candidate_ids = set(candidate_index)
    source_ids = [normalize_string(x) for x in (raw_block.get("source_ids") if isinstance(raw_block.get("source_ids"), list) else [])]
    source_ids = [x for x in source_ids if x in candidate_ids]
    # 如果模型漏 source_ids，不直接报废，但至少让后续可追溯。
    if not source_ids:
        return None, "source_ids 为空或不在候选集中"
    source_records = [candidate_index[source_id] for source_id in source_ids]

    category = normalize_slug(raw_block.get("category"), "scene")
    if category not in VALID_CATEGORIES:
        category = "scene"

    scene_type = normalize_slug(raw_block.get("scene_type"), "")
    if not scene_type or scene_type in {"general", "unknown"}:
        scene_type = pick_common_value(source_records, "scene_type", profile_name, {"general", "unknown"})
    scene_type = SCENE_TYPE_MAP.get(scene_type, scene_type)

    subject = normalize_slug(raw_block.get("subject"), "")
    if not subject or subject in {"general", "unknown"}:
        subject = pick_common_value(source_records, "subject", "general", {"general", "unknown"})

    subject_motion = normalize_slug(raw_block.get("subject_motion"), "")
    if not subject_motion or subject_motion in {"general", "unknown"}:
        subject_motion = pick_common_value(source_records, "subject_motion", "unknown", {"general", "unknown"})

    lighting = normalize_slug(raw_block.get("lighting"), "")
    if not lighting or lighting in {"general", "unknown"}:
        lighting = pick_common_value(source_records, "lighting", "unknown", {"general", "unknown"})
    lighting = LIGHTING_MAP.get(lighting, lighting)

    difficulty = normalize_slug(raw_block.get("difficulty"), "beginner")
    if difficulty not in VALID_DIFFICULTIES:
        difficulty = "beginner"

    parameter_type = [p for p in normalize_list(raw_block.get("parameter_type")) if p in VALID_PARAMETER_TYPES]
    if not parameter_type:
        parameter_type = [p for p in union_list_values(source_records, "parameter_type") if p in VALID_PARAMETER_TYPES]
    effect_type = normalize_effects(normalize_list(raw_block.get("effect_type")))
    if not effect_type:
        effect_type = normalize_effects(union_list_values(source_records, "effect_type"))

    block = {
        "id": f"{profile_name}_block_{sequence:03d}",
        "category": category,
        "scene_type": scene_type,
        "subject": subject,
        "subject_motion": subject_motion,
        "lighting": lighting,
        "effect_type": effect_type,
        "parameter_type": parameter_type,
        "difficulty": difficulty,
        "content": content,
        "library_tier": "core",
        "merge_profile": profile_name,
        "source_ids": source_ids,
        "source_rule_count": len(source_ids),
        "created_at": datetime.now().strftime("%Y-%m-%d"),
    }
    return block, ""


def enrich_block_sources(block: dict[str, Any], record_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    source_names: list[str] = []
    source_titles: list[str] = []
    source_urls: list[str] = []
    source_levels: list[str] = []
    seen_names: set[str] = set()
    seen_titles: set[str] = set()
    seen_urls: set[str] = set()
    seen_levels: set[str] = set()
    for source_id in block.get("source_ids", []):
        record = record_index.get(source_id, {})
        name = record.get("source_name", "")
        title = record.get("source_title", "")
        url = record.get("source_url", "")
        level = record.get("source_level", "")
        if name and name not in seen_names:
            seen_names.add(name)
            source_names.append(name)
        if title and title not in seen_titles:
            seen_titles.add(title)
            source_titles.append(title)
        if url and url not in seen_urls:
            seen_urls.add(url)
            source_urls.append(url)
        if level and level not in seen_levels:
            seen_levels.add(level)
            source_levels.append(level)
    block["source_names"] = source_names
    block["source_titles"] = source_titles
    block["source_urls"] = source_urls
    block["source_levels"] = source_levels
    return block


def write_jsonl(path: Path, records: list[dict[str, Any]], overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite or not path.exists() else "a"
    with path.open(mode, encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    write_jsonl(path, records, overwrite=False)


def collect_used_source_ids(blocks: list[dict[str, Any]]) -> set[str]:
    used_source_ids: set[str] = set()
    for block in blocks:
        for source_id in block.get("source_ids", []):
            if source_id:
                used_source_ids.add(str(source_id))
    return used_source_ids


def rebuild_block_sequence_by_profile(blocks: list[dict[str, Any]]) -> defaultdict[str, int]:
    sequence_by_profile: defaultdict[str, int] = defaultdict(int)
    for block in blocks:
        profile_name = normalize_string(block.get("merge_profile"))
        if not profile_name:
            block_id = normalize_string(block.get("id"))
            match = re.match(r"(.+)_block_(\d+)$", block_id)
            profile_name = match.group(1) if match else ""
        if profile_name:
            sequence_by_profile[profile_name] += 1
    return sequence_by_profile


def save_progress(
    progress_file: Path,
    completed_profiles: set[str],
    group_reports: list[dict[str, Any]],
    failed_groups: list[dict[str, Any]],
    core_output_file: Path,
    args: argparse.Namespace,
) -> None:
    payload = {
        "completed_profiles": sorted(completed_profiles),
        "group_reports": group_reports,
        "failed_groups": failed_groups,
        "core_output_file": str(core_output_file),
        "model": args.model,
        "top_n": args.top_n,
        "max_blocks_per_profile": args.max_blocks_per_profile,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(progress_file, payload)


def is_auxiliary_candidate(record: dict[str, Any], used_source_ids: set[str], seen_aux_contents: set[str]) -> tuple[bool, str]:
    record_id = record.get("id", "")
    if record_id in used_source_ids:
        return False, "已被 core block 使用"
    content = record.get("content", "")
    if len(content) < 30:
        return False, "content 过短"
    normalized_content = normalize_text_for_dedup(content)
    if normalized_content in seen_aux_contents:
        return False, "auxiliary content 重复"

    has_parameter = bool(record.get("parameter_type"))
    has_effect = bool(record.get("effect_type"))
    has_scene = record.get("scene_type") != "general"
    has_value_words = any(word in content for word in VALUE_WORDS)
    has_risk_words = any(word in content for word in RISK_WORDS)
    is_official = record.get("source_level") == "official"

    if has_parameter or has_effect or has_scene or has_value_words or has_risk_words or is_official:
        return True, ""
    return False, "缺少参数、效果、场景或操作价值"


def build_auxiliary_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": record.get("id"),
        "category": record.get("category"),
        "scene_type": record.get("scene_type"),
        "subject": record.get("subject"),
        "subject_motion": record.get("subject_motion"),
        "lighting": record.get("lighting"),
        "effect_type": record.get("effect_type"),
        "parameter_type": record.get("parameter_type"),
        "difficulty": record.get("difficulty"),
        "content": record.get("content"),
        "library_tier": "auxiliary",
        "source_name": record.get("source_name", ""),
        "source_title": record.get("source_title", ""),
        "source_url": record.get("source_url", ""),
        "source_level": record.get("source_level", ""),
        "page_file": record.get("page_file", ""),
        "raw_id": record.get("raw_id", ""),
        "cleaned_at": record.get("cleaned_at", ""),
    }


def summarize_distribution(records: list[dict[str, Any]], field: str) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for record in records:
        value = record.get(field)
        if isinstance(value, list):
            for item in value:
                counter[str(item)] += 1
        else:
            counter[str(value)] += 1
    return dict(counter.most_common())


def build_report(
    input_file: Path,
    raw_records: list[dict[str, Any]],
    valid_records: list[dict[str, Any]],
    invalid_records: list[dict[str, Any]],
    selected_profile_names: list[str],
    all_blocks: list[dict[str, Any]],
    aux_records: list[dict[str, Any]],
    unused_records: list[dict[str, Any]],
    failed_groups: list[dict[str, Any]],
    group_reports: list[dict[str, Any]],
    completed_profiles: set[str],
) -> dict[str, Any]:
    return {
        "input_file": str(input_file),
        "total_raw_records": len(raw_records),
        "valid_cleaned_records": len(valid_records),
        "invalid_cleaned_records": len(invalid_records),
        "profiles_total": len(selected_profile_names),
        "completed_profiles": len(completed_profiles),
        "core_blocks": len(all_blocks),
        "auxiliary_rules": len(aux_records),
        "unused_records": len(unused_records),
        "failed_groups": len(failed_groups),
        "scene_type_distribution": summarize_distribution(valid_records, "scene_type"),
        "parameter_type_distribution": summarize_distribution(valid_records, "parameter_type"),
        "effect_type_distribution": summarize_distribution(valid_records, "effect_type"),
        "core_scene_type_distribution": summarize_distribution(all_blocks, "scene_type"),
        "core_parameter_type_distribution": summarize_distribution(all_blocks, "parameter_type"),
        "group_reports": group_reports,
        "invalid_records": invalid_records[:200],
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def main() -> None:
    args = parse_args()
    input_file = Path(args.input_file)
    core_output_file = Path(args.core_output_file)
    aux_output_file = Path(args.aux_output_file)
    report_file = Path(args.report_file)
    failed_file = Path(args.failed_file)
    unused_file = Path(args.unused_file)
    progress_file = Path(args.progress_file)

    if not args.api_key and not args.dry_run:
        raise ValueError("未提供 API Key，请通过 --api-key、LLM_API_KEY 或 OPENAI_API_KEY 传入。dry-run 可不提供。")
    if not input_file.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_file}")

    raw_records = load_jsonl(input_file)

    valid_records: list[dict[str, Any]] = []
    invalid_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_raw_contents: set[str] = set()

    for raw in raw_records:
        record = normalize_record(raw)
        if record.get("id") in seen_ids:
            invalid_records.append({"id": record.get("id"), "reason": "id 重复", "record": raw})
            continue
        normalized_content = normalize_text_for_dedup(record.get("content", ""))
        if normalized_content in seen_raw_contents:
            invalid_records.append({"id": record.get("id"), "reason": "content 完全重复", "record": raw})
            continue
        ok, reason = validate_cleaned_record(record)
        if not ok:
            invalid_records.append({"id": record.get("id"), "reason": reason, "record": raw})
            continue
        seen_ids.add(record.get("id", ""))
        seen_raw_contents.add(normalized_content)
        valid_records.append(record)

    record_index = {record["id"]: record for record in valid_records if record.get("id")}

    selected_profile_names = list(MERGE_PROFILES.keys())
    if args.profiles.strip():
        requested = [name.strip() for name in args.profiles.split(",") if name.strip()]
        selected_profile_names = [name for name in requested if name in MERGE_PROFILES]
        missing = sorted(set(requested) - set(selected_profile_names))
        if missing:
            print(f"忽略不存在的任务包: {', '.join(missing)}")
    if args.max_groups > 0:
        selected_profile_names = selected_profile_names[: args.max_groups]

    all_blocks: list[dict[str, Any]] = []
    failed_groups: list[dict[str, Any]] = []
    group_reports: list[dict[str, Any]] = []
    completed_profiles: set[str] = set()

    if not args.dry_run:
        should_restart = args.restart or args.overwrite
        if should_restart:
            write_jsonl(core_output_file, [], overwrite=True)
            write_jsonl(aux_output_file, [], overwrite=True)
            write_json(failed_file, [])
            save_progress(progress_file, completed_profiles, group_reports, failed_groups, core_output_file, args)
            print("已指定 restart，本次将从头开始聚合。")
        elif progress_file.exists():
            progress = load_json(progress_file, {})
            completed_profiles = set(progress.get("completed_profiles", []))
            group_reports = [item for item in progress.get("group_reports", []) if isinstance(item, dict)]
            failed_groups = [item for item in progress.get("failed_groups", []) if isinstance(item, dict)]
            all_blocks = load_jsonl(core_output_file) if core_output_file.exists() else []
            completed_profiles.update(
                normalize_string(block.get("merge_profile"))
                for block in all_blocks
                if normalize_string(block.get("merge_profile"))
            )
            print(f"检测到进度文件，已完成 {len(completed_profiles)} 个任务包，将自动跳过这些任务包继续运行。")
        elif core_output_file.exists() and load_jsonl(core_output_file):
            all_blocks = load_jsonl(core_output_file)
            completed_profiles = {
                normalize_string(block.get("merge_profile"))
                for block in all_blocks
                if normalize_string(block.get("merge_profile"))
            }
            save_progress(progress_file, completed_profiles, group_reports, failed_groups, core_output_file, args)
            print(
                f"未发现进度文件，但检测到已有主库 {len(all_blocks)} 条；"
                f"已根据 merge_profile 反推完成 {len(completed_profiles)} 个任务包并继续运行。"
            )
        else:
            write_jsonl(core_output_file, [], overwrite=True)
            write_jsonl(aux_output_file, [], overwrite=True)
            write_json(failed_file, [])
            save_progress(progress_file, completed_profiles, group_reports, failed_groups, core_output_file, args)
            print("未发现可用进度，本次将从头开始聚合。")

    used_source_ids: set[str] = collect_used_source_ids(all_blocks)
    block_sequence_by_profile: defaultdict[str, int] = rebuild_block_sequence_by_profile(all_blocks)

    for idx, profile_name in enumerate(selected_profile_names, start=1):
        if not args.dry_run and profile_name in completed_profiles:
            print(f"跳过已完成任务包 {idx}/{len(selected_profile_names)}: {profile_name}")
            continue

        profile = MERGE_PROFILES[profile_name]
        candidates = select_candidates(valid_records, profile, args.min_score, args.top_n)
        group_report = {
            "profile": profile_name,
            "candidate_count": len(candidates),
            "candidate_ids": [record.get("id") for record in candidates],
            "candidate_scores": [
                {
                    "id": record.get("id"),
                    "relevance_score": record.get("merge_relevance_score"),
                    "quality_bonus": record.get("merge_quality_bonus"),
                    "total_score": record.get("merge_total_score"),
                }
                for record in candidates
            ],
            "generated_blocks": 0,
        }
        print(f"处理任务包 {idx}/{len(selected_profile_names)}: {profile_name}，候选 {len(candidates)} 条")

        if len(candidates) < 2:
            group_report["status"] = "skipped_not_enough_candidates"
            group_reports = [item for item in group_reports if item.get("profile") != profile_name]
            group_reports.append(group_report)
            if not args.dry_run:
                completed_profiles.add(profile_name)
                save_progress(progress_file, completed_profiles, group_reports, failed_groups, core_output_file, args)
                print(f"任务包 {profile_name} 候选不足，已记录进度。")
            continue

        if args.dry_run:
            group_report["status"] = "dry_run"
            group_reports.append(group_report)
            continue

        try:
            user_prompt = build_user_prompt(profile_name, candidates, args.max_blocks_per_profile)
            response_text = call_merge_model_with_retry(args, user_prompt)
            raw_blocks = parse_blocks(response_text)
        except Exception as exc:
            group_report["status"] = "failed"
            group_report["error"] = str(exc)
            group_reports = [item for item in group_reports if item.get("profile") != profile_name]
            group_reports.append(group_report)
            if not args.dry_run:
                failed_groups = [item for item in failed_groups if item.get("profile") != profile_name]
                failed_groups.append({
                    "profile": profile_name,
                    "reason": str(exc),
                    "candidate_ids": [record.get("id") for record in candidates],
                    "failed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })
                write_json(failed_file, failed_groups)
                save_progress(progress_file, completed_profiles, group_reports, failed_groups, core_output_file, args)
                print(f"任务包 {profile_name} 聚合失败，已写入失败日志；下次运行会重新尝试该任务包。")
            if args.sleep > 0:
                time.sleep(args.sleep)
            continue

        candidate_index = {record.get("id", ""): record for record in candidates if record.get("id")}
        accepted_blocks_for_group = 0
        block_errors: list[dict[str, Any]] = []
        for raw_block in raw_blocks[: args.max_blocks_per_profile]:
            block_sequence_by_profile[profile_name] += 1
            block, reason = normalize_block(raw_block, profile_name, block_sequence_by_profile[profile_name], candidate_index)
            if not block:
                block_errors.append({"reason": reason, "raw_block": raw_block})
                continue
            block = enrich_block_sources(block, record_index)
            all_blocks.append(block)
            used_source_ids.update(block.get("source_ids", []))
            accepted_blocks_for_group += 1

        group_report["generated_blocks"] = accepted_blocks_for_group
        group_report["block_errors"] = block_errors
        group_report["status"] = "ok" if accepted_blocks_for_group > 0 else "no_valid_blocks"
        group_reports = [item for item in group_reports if item.get("profile") != profile_name]
        group_reports.append(group_report)
        if not args.dry_run:
            if accepted_blocks_for_group > 0:
                append_jsonl(core_output_file, all_blocks[-accepted_blocks_for_group:])
            completed_profiles.add(profile_name)
            failed_groups = [item for item in failed_groups if item.get("profile") != profile_name]
            write_json(failed_file, failed_groups)
            save_progress(progress_file, completed_profiles, group_reports, failed_groups, core_output_file, args)
            print(
                f"任务包 {profile_name} 已保存：新增主库 block {accepted_blocks_for_group} 条，"
                f"累计完成 {len(completed_profiles)}/{len(selected_profile_names)}。"
            )

        if args.sleep > 0:
            time.sleep(args.sleep)

    aux_records: list[dict[str, Any]] = []
    unused_records: list[dict[str, Any]] = []
    seen_aux_contents: set[str] = set()
    for record in valid_records:
        ok, reason = is_auxiliary_candidate(record, used_source_ids, seen_aux_contents)
        if ok:
            aux_records.append(build_auxiliary_record(record))
            seen_aux_contents.add(normalize_text_for_dedup(record.get("content", "")))
        else:
            unused_records.append({"id": record.get("id"), "reason": reason, "record": record})

    report = build_report(
        input_file=input_file,
        raw_records=raw_records,
        valid_records=valid_records,
        invalid_records=invalid_records,
        selected_profile_names=selected_profile_names,
        all_blocks=all_blocks,
        aux_records=aux_records,
        unused_records=unused_records,
        failed_groups=failed_groups,
        group_reports=group_reports,
        completed_profiles=completed_profiles,
    )

    if args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    write_jsonl(aux_output_file, aux_records, overwrite=True)
    write_json(report_file, report)
    write_json(failed_file, failed_groups)
    write_json(unused_file, unused_records)
    save_progress(progress_file, completed_profiles, group_reports, failed_groups, core_output_file, args)

    print("\n处理完成")
    print(f"Core blocks: {len(all_blocks)} -> {core_output_file}")
    print(f"Auxiliary rules: {len(aux_records)} -> {aux_output_file}")
    print(f"Report: {report_file}")
    print(f"Failed groups: {failed_file}")
    print(f"Unused records: {unused_file}")
    print(f"Progress: {progress_file}")
    if failed_groups:
        print(f"仍有 {len(failed_groups)} 个任务包失败；保持当前进度文件，重新运行脚本会自动重试失败任务包。")


if __name__ == "__main__":
    main()
