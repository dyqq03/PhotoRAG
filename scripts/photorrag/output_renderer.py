#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render pipeline result as user-facing Markdown."""

from __future__ import annotations

from .constants import PARAMETER_CN_NAMES
from .schemas import (
    Evidence,
    ExifInfo,
    ImageDiagnosis,
    ParameterAdvice,
    QueryPlan,
    RuleRecommendation,
    SceneAnalysis,
    SelfCheckResult,
    VisionAnalysis,
)


MODEL_ONLY_NOTE = "由大模型生成，无证据样例检查"


def render_markdown(
    user_input: str,
    scene: SceneAnalysis,
    query_plan: QueryPlan,
    evidences: list[Evidence],
    rule_recommendation: RuleRecommendation,
    advice: ParameterAdvice,
    self_check: SelfCheckResult,
    exif_info: ExifInfo | None = None,
    vision_analysis: VisionAnalysis | None = None,
    image_diagnosis: ImageDiagnosis | None = None,
) -> str:
    lines: list[str] = []
    lines.append("# PhotoRAG 参数建议")
    lines.append("")
    lines.append(f"用户问题：{user_input}")
    lines.append("")
    lines.append("## 场景解析")
    lines.append(f"- 场景：{scene.scene_type}")
    lines.append(f"- 光线：{scene.lighting}")
    lines.append(f"- 主体：{scene.subject}")
    lines.append(f"- 运动状态：{scene.subject_motion}")
    lines.append(f"- 目标效果：{', '.join(scene.desired_effect) if scene.desired_effect else 'unknown'}")
    lines.append(f"- 当前问题：{scene.problem}")
    lines.append("")

    if exif_info or vision_analysis or image_diagnosis:
        lines.append("## 图片分析")
        if exif_info:
            lines.append("EXIF：")
            if exif_info.has_exif:
                exif_rows = {
                    "相机": exif_info.camera_model,
                    "镜头": exif_info.lens_model,
                    "焦距": exif_info.focal_length,
                    "等效焦距": exif_info.focal_length_35mm,
                    "光圈": exif_info.aperture,
                    "快门": exif_info.shutter_speed,
                    "ISO": str(exif_info.iso),
                    "白平衡": exif_info.white_balance,
                    "闪光灯": exif_info.flash,
                }
                for key, value in exif_rows.items():
                    if value and value != "unknown":
                        lines.append(f"- {key}：{value}")
            else:
                lines.append("- 未读取到 EXIF。")
            for item in exif_info.warnings:
                lines.append(f"- {item}")
        if vision_analysis:
            lines.append("")
            lines.append("视觉分析：")
            if vision_analysis.enabled and not vision_analysis.error:
                lines.append(f"- 场景：{vision_analysis.scene_type}")
                lines.append(f"- 光线：{vision_analysis.lighting}")
                lines.append(f"- 主体：{vision_analysis.subject}")
                lines.append(f"- 画质问题：{', '.join(vision_analysis.image_quality_issue) or 'unknown'}")
                lines.append(f"- 置信度：{vision_analysis.confidence:.2f}")
            else:
                lines.append(f"- {vision_analysis.error or '视觉分析未启用。'}")
        if image_diagnosis:
            lines.append("")
            lines.append("当前照片诊断：")
            for item in image_diagnosis.parameter_mismatches or image_diagnosis.issues:
                lines.append(f"- {item}")
            if image_diagnosis.assumptions:
                lines.append("诊断假设：")
                for item in image_diagnosis.assumptions:
                    lines.append(f"- {item}")
        lines.append("")

    lines.append("## Query 改写")
    for query in query_plan.queries:
        lines.append(f"- {query}")
    lines.append("")

    lines.append("## 规则引擎")
    if rule_recommendation.recommended_range:
        lines.append("推荐范围：")
        for parameter, value in rule_recommendation.recommended_range.items():
            name = PARAMETER_CN_NAMES.get(parameter, parameter)
            lines.append(f"- {name}：{value}")
    if rule_recommendation.hard_constraints:
        lines.append("")
        lines.append("硬约束：")
        for parameter, value in rule_recommendation.hard_constraints.items():
            name = PARAMETER_CN_NAMES.get(parameter, parameter)
            lines.append(f"- {name}：{value}")
    if rule_recommendation.conflicts:
        lines.append("")
        lines.append("冲突提醒：")
        for item in rule_recommendation.conflicts:
            lines.append(f"- {item}")
    if rule_recommendation.applied_rules:
        lines.append("")
        lines.append("应用规则：")
        for item in rule_recommendation.applied_rules:
            lines.append(f"- {item}")
    lines.append("")

    lines.append("## 参数建议")
    if _is_model_only(advice):
        lines.append(f"生成来源：{MODEL_ONLY_NOTE}")
        lines.append("")

    if advice.scene_judgement:
        lines.append(f"场景判断：{advice.scene_judgement}")
        lines.append("")
    if advice.assumptions:
        lines.append("假设：")
        for item in advice.assumptions:
            lines.append(f"- {item}")
        lines.append("")

    if advice.evidence_ids:
        lines.append(f"引用证据：{_render_evidence_refs(advice.evidence_ids, evidences)}")
        lines.append("")

    if advice.recommended_parameters:
        lines.append("| 参数 | 建议 | 原因 | 风险 |")
        lines.append("|---|---|---|---|")
        for item in advice.recommended_parameters:
            name = PARAMETER_CN_NAMES.get(item.normalized_parameter, item.parameter)
            lines.append(f"| {name} | {item.value} | {item.reason} | {item.risk or '-'} |")
        lines.append("")
    else:
        lines.append("未生成可靠参数表。系统没有足够可靠的检索证据或结构化生成结果，因此不会编造调参方案。")
        lines.append("")

    if advice.priority:
        lines.append("## 调参优先级")
        for index, item in enumerate(advice.priority, start=1):
            lines.append(f"{index}. {item}")
        lines.append("")

    if advice.risks:
        lines.append("## 风险提醒")
        for item in advice.risks:
            lines.append(f"- {item}")
        lines.append("")

    if advice.alternatives:
        lines.append("## 替代方案")
        for item in advice.alternatives:
            lines.append(f"- {item}")
        lines.append("")

    lines.append("## 检索证据")
    for index, item in enumerate(evidences, start=1):
        source = item.source_name or "unknown"
        url = item.source_urls[0] if item.source_urls else ""
        suffix = f" ({url})" if url else ""
        lines.append(
            f"- E{index} `{item.id}` score={item.final_score:.4f} "
            f"scene={item.scene_type} params={','.join(item.parameter_type) or 'unknown'} source={source}{suffix}"
        )
    lines.append("")

    lines.append("## 自检")
    lines.append(f"- 通过：{self_check.passed}")
    for item in self_check.warnings:
        lines.append(f"- {item}")
    for item in self_check.evidence_warnings:
        lines.append(f"- {item}")

    lines.append("")
    lines.append("## 备注")
    knowledge_items = advice.knowledge_base_logic or _infer_knowledge_base_logic(advice, evidences)
    model_items = advice.model_supplements
    lines.append(
        "- 以下参数逻辑来自知识库："
        + ("、".join(knowledge_items) if knowledge_items else "无明确检索证据支持")
    )
    lines.append(
        "- 以下内容由大模型补充："
        + ("、".join(model_items) if model_items else "无")
    )

    return "\n".join(lines).strip() + "\n"


def _render_evidence_refs(refs: list[str], evidences: list[Evidence]) -> str:
    display_to_id = {f"E{index}": item.id for index, item in enumerate(evidences, start=1)}
    id_to_display = {item.id: f"E{index}" for index, item in enumerate(evidences, start=1)}

    rendered: list[str] = []
    for raw_ref in refs:
        ref = raw_ref.strip().strip("[]")
        if not ref:
            continue
        upper_ref = ref.upper()
        if upper_ref in display_to_id:
            rendered.append(f"{upper_ref} (`{display_to_id[upper_ref]}`)")
        elif ref in id_to_display:
            rendered.append(f"{id_to_display[ref]} (`{ref}`)")
        else:
            rendered.append(ref)
    return "、".join(rendered) if rendered else "未引用"


def _is_model_only(advice: ParameterAdvice) -> bool:
    return any(MODEL_ONLY_NOTE in item for item in advice.assumptions)


def _infer_knowledge_base_logic(advice: ParameterAdvice, evidences: list[Evidence]) -> list[str]:
    if _is_model_only(advice) or not evidences:
        return []

    referenced_ids = {item.strip().strip("[]") for item in advice.evidence_ids}
    selected: list[Evidence] = []
    for index, evidence in enumerate(evidences, start=1):
        if not referenced_ids or evidence.id in referenced_ids or f"E{index}" in referenced_ids:
            selected.append(evidence)

    parameter_names: list[str] = []
    seen: set[str] = set()
    for evidence in selected:
        for parameter in evidence.parameter_type:
            name = PARAMETER_CN_NAMES.get(parameter, parameter)
            if name not in seen:
                seen.add(name)
                parameter_names.append(name)
    return parameter_names
