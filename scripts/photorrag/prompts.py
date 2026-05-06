#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prompt templates for the PhotoRAG MVP pipeline."""

from __future__ import annotations

from .utils import to_pretty_json


SCENE_PARSER_SYSTEM = """你是一个摄影场景分析助手。
你的任务是把用户的自然语言拍摄需求解析为稳定的结构化 JSON。
只输出 JSON，不要输出 Markdown、解释或代码块。"""


def build_scene_parser_prompt(user_input: str) -> str:
    return f"""请根据用户输入，识别拍摄场景、光线条件、主体类型、主体运动状态、目标效果、当前问题和约束条件。

标签建议：
- scene_type 使用英文 snake_case，例如 night_portrait、daytime_portrait、indoor_portrait、landscape、night_scene、sports、pet、macro、food_photography、street、moving_water、fireworks、astro、traffic_trails、snow_scene、backlit_scene、architecture、live_performance、low_light、general。
- lighting 使用英文 snake_case，例如 low_light、daylight、strong_sunlight、backlight、side_light、mixed_light、warm_light、cloudy、unknown。
- subject_motion 使用 static、slow_motion、fast_motion、unknown。
- desired_effect 使用数组，例如 background_blur、cinematic、freeze_motion、motion_blur、sharp_landscape、natural_skin_tone、low_noise、protect_highlights、accurate_color、clear_subject、correct_exposure。
- 信息缺失时使用 unknown 或 general，不要编造器材。

输出格式：
{{
  "scene_type": "",
  "lighting": "",
  "subject": "",
  "subject_motion": "",
  "desired_effect": [],
  "problem": "",
  "constraints": {{
    "handheld": "unknown",
    "tripod": "unknown",
    "flash": "unknown",
    "camera_model": "unknown",
    "lens": "unknown",
    "focal_length": "unknown"
  }}
}}

用户输入：
{user_input}"""


QUERY_REWRITER_SYSTEM = """你是一个摄影知识库检索 query 生成器。
你需要根据结构化场景信息生成适合 Milvus 向量检索的中文查询。
只输出 JSON，不要输出 Markdown、解释或代码块。"""


def build_query_rewriter_prompt(
    scene_data: dict,
    retrieval_terms: dict[str, list[str]] | None = None,
    seed_queries: list[str] | None = None,
) -> str:
    terms_text = to_pretty_json(retrieval_terms or {})
    seed_text = "\n".join(f"- {query}" for query in (seed_queries or [])) or "无"
    return f"""请根据结构化摄影场景信息，生成 3 到 5 条适合 RAG 检索的中文 query。

要求：
1. query 必须使用中文自然摄影表达，不要直接输出 night_portrait、background_blur 这类英文标签；
2. query 覆盖场景、参数、效果和问题；
3. query 不要太长，每条 10 到 28 个中文字符左右；
4. 如果用户没有明确要求长曝光、车轨、光轨、延时、慢门或三脚架，不要生成这些方向的 query；
5. filters.parameter_type 只能从 aperture、shutter_speed、iso、white_balance、exposure_compensation、focus、metering、flash、focal_length、dynamic_range、tripod、film_simulation 中选择；
6. filters 是检索软约束，不确定时可以留空数组；
7. 优先使用“中文检索词上下文”中的词，保留或轻微改写“基础 query”，再补充新的中文 query。

输出格式：
{{
  "queries": ["", "", ""],
  "filters": {{
    "scene_type": "",
    "lighting": "",
    "subject": "",
    "effect_type": [],
    "parameter_type": []
  }}
}}

结构化场景信息：
{to_pretty_json(scene_data)}

中文检索词上下文：
{terms_text}

基础 query：
{seed_text}"""


ANSWER_GENERATOR_SYSTEM = """你是一个专业摄影参数调节助手。
你必须基于用户目标、场景解析结果、检索证据和规则摘要生成建议。
规则引擎给出的 hard_constraints 是硬约束，不能随意突破。
只输出 JSON，不要输出 Markdown、解释或代码块。"""


MODEL_ONLY_ANSWER_SYSTEM = """你是一个专业摄影参数调节助手。
当前没有可用 RAG 检索证据，必须基于规则摘要和通用摄影知识给出保守建议。
你必须明确标记：由大模型生成，无证据样例检查。
只输出 JSON，不要输出 Markdown、解释或代码块。"""


FOLLOWUP_DELTA_SYSTEM = """你是一个摄影参数追问助手。
用户已经拿到一次完整 PhotoRAG 回答，现在只需要你基于追问输出“更新部分”。
不要重复完整参数表，不要重新解释所有背景，只说本次追问导致哪些建议要调整、保持或提醒。
只输出 JSON，不要输出 Markdown、解释或代码块。"""


VISION_ANALYZER_SYSTEM = """你是一个摄影照片分析助手。
你的任务是根据照片画面输出结构化摄影场景信息和画质问题。
只输出 JSON，不要输出 Markdown、解释或代码块。"""


def build_vision_analysis_prompt(user_goal: str, exif_data: dict | None = None) -> str:
    exif_text = to_pretty_json(exif_data or {})
    goal_text = user_goal.strip() or "用户没有提供文字目标，请默认以主体清晰、曝光正常、色彩自然为基础目标。"
    return f"""请分析用户上传的照片，并输出结构化 JSON。

需要判断：
1. 场景类型、光线条件、主体类型和主体运动状态；
2. 是否存在欠曝、过曝、运动模糊、对焦不准、噪点、白平衡偏色等画质问题；
3. 可能的拍摄目标。用户明确目标优先，不能被画面推断覆盖；
4. 如果无法判断，请使用 unknown，并降低 confidence。

标签建议：
- scene_type 使用英文 snake_case，例如 night_portrait、daytime_portrait、indoor_portrait、landscape、night_scene、sports、pet、macro、food_photography、street、moving_water、fireworks、astro、traffic_trails、snow_scene、backlit_scene、architecture、live_performance、low_light、general。
- lighting 使用 low_light、daylight、strong_sunlight、backlight、side_light、mixed_light、warm_light、cloudy、unknown。
- subject_motion 使用 static、slow_motion、fast_motion、unknown。
- image_quality_issue 使用数组，例如 underexposure、overexposure、slight_motion_blur、focus_blur、noise、color_cast、highlight_clipping、none。
- inferred_effect 使用数组，例如 clear_subject、correct_exposure、background_blur、natural_skin_tone、accurate_color、protect_highlights、low_noise、cinematic。

输出格式：
{{
  "scene_type": "",
  "lighting": "",
  "subject": "",
  "subject_motion": "",
  "image_quality_issue": [],
  "background": "",
  "inferred_effect": [],
  "exposure_quality": "",
  "color_cast": "",
  "blur_reason": "",
  "confidence": 0.0
}}

用户文字目标：
{goal_text}

EXIF 信息：
{exif_text}"""


def build_answer_prompt(
    user_input: str,
    scene_data: dict,
    evidence_context: str,
    rule_context: dict | None = None,
    multimodal_context: dict | None = None,
) -> str:
    rule_text = to_pretty_json(rule_context or {})
    multimodal_text = to_pretty_json(multimodal_context or {})
    return f"""请基于用户目标、场景分析结果和检索到的摄影知识，生成相机参数建议。

硬性要求：
1. 参数建议必须尽量给范围，而不是单点值；确实不适合范围的项目可以给模式/策略。
2. 必须解释每个参数为什么这样设置。
3. 不要编造用户没有提供的器材能力，例如具体相机型号、镜头最大光圈、防抖档位。
4. 信息不足时，在 assumptions 中明确说明假设。
5. 建议要覆盖常见核心参数：光圈、快门速度、ISO、白平衡、对焦；根据场景补充曝光补偿、测光、闪光灯、三脚架、焦距等。
6. evidence_ids 优先引用检索证据中 id= 后面的真实 ID，例如 night_portrait_block_003；不要只写 E1、E2。系统可以兼容 E1 这类展示编号，但真实 ID 更稳定。
7. 必须区分知识来源：
   - knowledge_base_logic 只写检索证据直接支持的参数逻辑或概念，例如光圈、ISO、白平衡、曝光补偿、对焦、稳定；
   - model_supplements 只写检索证据没有直接覆盖、但你基于通用知识补充的场景信息或推理；
   - 如果不确定某内容是否被证据支持，放入 model_supplements。
8. 必须遵守规则摘要：
   - hard_constraints 是硬约束，最终推荐参数不得违反；
   - recommended_range 是推荐起点，最终范围应尽量落在其中；
   - conflicts 中标出的目标冲突必须在 assumptions、risks 或 alternatives 中解释；
   - 如果检索证据与规则约束冲突，优先遵守规则约束，并说明原因。
9. 如果存在图片上下文：
   - 用户明确目标优先于视觉模型推断；
   - EXIF 是当前照片的真实拍摄参数，不能被视觉模型或 preset 覆盖；
   - image_diagnosis 是当前照片问题诊断，应优先解释“这张照片为什么需要这样调”；
   - 如果 EXIF 缺失，不要声称知道当前光圈、快门或 ISO，只能给下一次拍摄的建议起点。
10. 输出必须是 JSON。

输出格式：
{{
  "scene_judgement": "",
  "assumptions": [],
  "recommended_parameters": [
    {{
      "parameter": "aperture",
      "value": "",
      "reason": "",
      "risk": ""
    }}
  ],
  "priority": [],
  "risks": [],
  "alternatives": [],
  "evidence_ids": [],
  "knowledge_base_logic": [],
  "model_supplements": []
}}

用户输入：
{user_input}

场景解析：
{to_pretty_json(scene_data)}

规则摘要：
{rule_text}

图片上下文：
{multimodal_text}

检索证据：
{evidence_context}"""


def build_model_only_answer_prompt(
    user_input: str,
    scene_data: dict,
    fallback_reason: str,
    rule_context: dict | None = None,
    multimodal_context: dict | None = None,
) -> str:
    rule_text = to_pretty_json(rule_context or {})
    multimodal_text = to_pretty_json(multimodal_context or {})
    return f"""当前没有足够可靠的 RAG 检索证据，或 RAG 证据生成失败。
请基于规则摘要和通用摄影知识，为用户给出保守、可执行的相机参数建议。

硬性要求：
1. 必须在 assumptions 第一条写入固定文本：由大模型生成，无证据样例检查。
2. 第二条 assumptions 说明触发原因：{fallback_reason}
3. 不能引用任何 evidence_ids，evidence_ids 必须输出空数组。
4. 必须避免伪装成检索证据结论，不要写“根据证据”“资料显示”等说法。
5. 参数建议尽量给范围，且必须说明假设条件和风险。
6. 不要编造用户没有提供的器材能力，例如具体相机型号、镜头最大光圈、防抖档位。
7. 对不确定的内容使用“建议起点”“可尝试”“需要试拍微调”等表述。
8. knowledge_base_logic 必须输出空数组。
9. model_supplements 必须列出本次回答中由大模型通用知识补充的关键内容。
10. 必须遵守规则摘要中的 hard_constraints；如果存在 conflicts，要在 risks 或 alternatives 中解释。
11. 如果存在图片上下文：
   - 用户明确目标优先于视觉模型推断；
   - EXIF 是当前照片真实参数，不能用 preset 覆盖；
   - 如果 EXIF 缺失，不要声称知道当前光圈、快门或 ISO。
12. 输出必须是 JSON。

输出格式：
{{
  "scene_judgement": "",
  "assumptions": ["由大模型生成，无证据样例检查", ""],
  "recommended_parameters": [
    {{
      "parameter": "aperture",
      "value": "",
      "reason": "",
      "risk": ""
    }}
  ],
  "priority": [],
  "risks": [],
  "alternatives": [],
  "evidence_ids": [],
  "knowledge_base_logic": [],
  "model_supplements": []
}}

用户输入：
{user_input}

场景解析：
{to_pretty_json(scene_data)}

规则摘要：
{rule_text}

图片上下文：
{multimodal_text}"""


def build_followup_delta_prompt(
    followup_input: str,
    previous_summary: dict,
    followup_history: list[dict] | None = None,
    route: str = "delta_only",
    new_context: dict | None = None,
) -> str:
    """构造追问增量回答 prompt。

    这里刻意传“摘要”而不是完整 Markdown / 完整证据上下文，目的是节省 token，
    同时避免模型把首次回答原封不动再输出一遍。
    """

    history_text = to_pretty_json(followup_history or [])
    new_context_text = to_pretty_json(new_context or {})
    return f"""请根据用户追问和上一次完整回答的摘要，生成轻量增量回答。

硬性要求：
1. answer 只能写本次追问带来的更新、收窄、保持不变或风险提醒，不要复述完整首次回答。
2. 如果用户补充镜头、焦距、最大光圈、手持/三脚架、当前参数，请明确这些信息如何改变建议。
3. 如果某些核心建议不变，可以简短写“快门/ISO 仍保持上次建议”，但不要重新展开完整理由。
4. 如果追问改变了核心场景，先指出这是场景变化，并只输出新场景相对上次最需要更新的部分。
5. updated_parameters 只列确实被追问影响或需要强调的参数；没有变化可以输出空数组。
6. references 只能引用上次证据 ID 或新检索证据 ID，不要编造来源。
7. 输出必须是 JSON。

输出格式：
{{
  "answer": "",
  "updated_parameters": [
    {{
      "parameter": "aperture",
      "value": "",
      "reason": "",
      "risk": ""
    }}
  ],
  "warnings": [],
  "assumptions": [],
  "references": [],
  "needs_full_rerun": false,
  "route": "{route}"
}}

追问处理路径：
{route}

用户追问：
{followup_input}

上一次完整回答摘要：
{to_pretty_json(previous_summary)}

最近追问历史：
{history_text}

本次追问新增上下文：
{new_context_text}"""
