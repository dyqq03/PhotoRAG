#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LangGraph 状态定义。

LangGraph 的核心思想是：所有节点都读取同一个 State，并返回“要更新的字段”。
这里的 ``PhotoRAGState`` 就是整条 RAG 工作流的共享黑板：

1. 前面的节点写入 ``scene``、``query_plan``、``evidences``。
2. 后面的节点继续读取这些字段，生成 ``advice``、``self_check``。
3. 最后一个节点把所有中间结果组装成原项目一直返回的 ``PipelineResult``。

注意：TypedDict 只负责给编辑器和初学者一个清晰结构，运行时仍然是普通 dict。
"""

from __future__ import annotations

from typing import Any, TypedDict

from .schemas import (
    Evidence,
    ExifInfo,
    ImageDiagnosis,
    ParameterAdvice,
    PipelineResult,
    QueryPlan,
    RuleRecommendation,
    SceneAnalysis,
    SelfCheckResult,
    VisionAnalysis,
    FollowupResult,
)


class PhotoRAGState(TypedDict, total=False):
    """PhotoRAG LangGraph 的共享状态。

    ``total=False`` 表示字段可以逐步出现。比如刚进入图时只有
    ``user_input`` / ``image_path``，执行完检索节点后才会出现 ``evidences``。
    这种“逐步填充 state”的方式，是学习 LangGraph 最重要的概念之一。
    """

    # 输入相关字段
    user_input: str
    display_input: str
    image_path: str
    input_mode: str

    # 场景理解相关字段
    text_scene: SceneAnalysis | None
    scene: SceneAnalysis
    exif_info: ExifInfo | None
    vision_analysis: VisionAnalysis | None
    image_diagnosis: ImageDiagnosis | None

    # RAG 检索相关字段
    query_plan: QueryPlan
    evidences: list[Evidence]
    evidence_context: str

    # 规则、生成、自检相关字段
    rule_recommendation: RuleRecommendation
    multimodal_context: dict[str, Any] | None
    advice: ParameterAdvice
    self_check: SelfCheckResult
    final_markdown: str
    followup_suggestions: list[str]

    # 最终返回对象。保留这个字段可以让 run()/run_multimodal() 的外部接口不变。
    result: PipelineResult

    # 追问图使用的字段。追问图和首次回答图共用一个 state 类型，便于学习对照。
    followup_input: str
    previous_result: PipelineResult
    followup_history: list[FollowupResult]
    followup_route: str
    followup_scene: SceneAnalysis
    followup_query_plan: QueryPlan
    followup_evidences: list[Evidence]
    followup_evidence_context: str
    followup_rule_recommendation: RuleRecommendation
    followup_result: FollowupResult
