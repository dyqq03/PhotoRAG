#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate camera parameter advice from scene and retrieved evidence."""

from __future__ import annotations

from .config import PhotoRAGConfig
from .llm_client import OpenAICompatibleClient
from .prompts import (
    ANSWER_GENERATOR_SYSTEM,
    MODEL_ONLY_ANSWER_SYSTEM,
    build_answer_prompt,
    build_model_only_answer_prompt,
)
from .rule_engine import build_rule_prompt_context
from .schemas import Evidence, ParameterAdvice, RuleRecommendation, SceneAnalysis
from .utils import extract_json


MODEL_ONLY_NOTE = "由大模型生成，无证据样例检查"


class AnswerGenerator:
    def __init__(self, llm: OpenAICompatibleClient, config: PhotoRAGConfig) -> None:
        self.llm = llm
        self.config = config

    def generate(
        self,
        user_input: str,
        scene: SceneAnalysis,
        evidence_context: str,
        evidences: list[Evidence],
        rule_recommendation: RuleRecommendation | None = None,
        force_model_only_reason: str | None = None,
        multimodal_context: dict | None = None,
    ) -> ParameterAdvice:
        if force_model_only_reason:
            return self._model_only_advice(
                user_input=user_input,
                scene=scene,
                rule_recommendation=rule_recommendation,
                fallback_reason=force_model_only_reason,
                multimodal_context=multimodal_context,
            )

        if not evidences:
            return self._model_only_advice(
                user_input=user_input,
                scene=scene,
                rule_recommendation=rule_recommendation,
                fallback_reason="未检索到分数足够高的相关摄影知识。",
                multimodal_context=multimodal_context,
            )

        try:
            raw = self.llm.chat(
                messages=[
                    {"role": "system", "content": ANSWER_GENERATOR_SYSTEM},
                    {
                        "role": "user",
                        "content": build_answer_prompt(
                            user_input,
                            scene.to_dict(),
                            evidence_context,
                            build_rule_prompt_context(rule_recommendation),
                            multimodal_context=multimodal_context,
                        ),
                    },
                ],
                temperature=self.config.temperature,
                max_tokens=2400,
                force_json=True,
            )
            data = extract_json(raw)
            if not isinstance(data, dict):
                raise ValueError("参数建议输出不是 JSON 对象。")
            advice = ParameterAdvice.from_dict(data, raw_text=raw)
            if not advice.recommended_parameters:
                raise ValueError("参数建议缺少 recommended_parameters。")
            return advice
        except Exception as exc:
            if not self.config.allow_heuristic_fallback:
                raise
            return self._model_only_advice(
                user_input=user_input,
                scene=scene,
                rule_recommendation=rule_recommendation,
                fallback_reason=f"RAG 参数建议生成失败：{type(exc).__name__}: {str(exc)[:180]}",
                multimodal_context=multimodal_context,
            )

    def _model_only_advice(
        self,
        user_input: str,
        scene: SceneAnalysis,
        rule_recommendation: RuleRecommendation | None,
        fallback_reason: str,
        multimodal_context: dict | None = None,
    ) -> ParameterAdvice:
        if not self.config.allow_model_only_fallback:
            return self._failure_advice(scene, reason=fallback_reason)

        try:
            raw = self.llm.chat(
                messages=[
                    {"role": "system", "content": MODEL_ONLY_ANSWER_SYSTEM},
                    {
                        "role": "user",
                        "content": build_model_only_answer_prompt(
                            user_input=user_input,
                            scene_data=scene.to_dict(),
                            fallback_reason=fallback_reason,
                            rule_context=build_rule_prompt_context(rule_recommendation),
                            multimodal_context=multimodal_context,
                        ),
                    },
                ],
                temperature=self.config.temperature,
                max_tokens=2200,
                force_json=True,
            )
            data = extract_json(raw)
            if not isinstance(data, dict):
                raise ValueError("无证据模型回答输出不是 JSON 对象。")
            advice = ParameterAdvice.from_dict(data, raw_text=raw)
            if not advice.recommended_parameters:
                raise ValueError("无证据模型回答缺少 recommended_parameters。")
            advice.evidence_ids = []
            advice.knowledge_base_logic = []
            if not advice.model_supplements:
                advice.model_supplements = ["本次参数建议由大模型基于通用摄影知识补充。"]
            advice.assumptions = self._ensure_model_only_note(advice.assumptions, fallback_reason)
            return advice
        except Exception as exc:
            return self._failure_advice(
                scene,
                reason=(
                    f"{fallback_reason} 同时无证据模型回答失败："
                    f"{type(exc).__name__}: {str(exc)[:180]}"
                ),
            )

    @staticmethod
    def _failure_advice(
        scene: SceneAnalysis,
        reason: str,
        evidences: list[Evidence] | None = None,
    ) -> ParameterAdvice:
        evidences = evidences or []

        return ParameterAdvice(
            scene_judgement=f"{scene.scene_type}，光线 {scene.lighting}，主体 {scene.subject}。",
            assumptions=[reason],
            recommended_parameters=[],
            priority=[],
            risks=["当前没有生成可靠参数建议。请检查检索证据、模型输出格式或降低 min_evidence_score 后重试。"],
            alternatives=[],
            evidence_ids=[item.id for item in evidences[:5]],
            knowledge_base_logic=[],
            model_supplements=[],
        )

    @staticmethod
    def _ensure_model_only_note(assumptions: list[str], fallback_reason: str) -> list[str]:
        cleaned = [item for item in assumptions if item and item != MODEL_ONLY_NOTE]
        reason_text = f"触发原因：{fallback_reason}"
        if not any("触发原因" in item for item in cleaned):
            cleaned.insert(0, reason_text)
        return [MODEL_ONLY_NOTE, *cleaned]
