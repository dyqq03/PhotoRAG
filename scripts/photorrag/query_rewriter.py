#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Structured scene to multiple retrieval queries."""

from __future__ import annotations

from .config import PhotoRAGConfig
from .heuristics import heuristic_query_rewrite
from .llm_client import OpenAICompatibleClient
from .prompts import QUERY_REWRITER_SYSTEM, build_query_rewriter_prompt
from .query_terms import build_retrieval_terms, build_seed_queries, infer_parameter_types
from .schemas import QueryPlan, SceneAnalysis
from .utils import extract_json


class QueryRewriter:
    def __init__(self, llm: OpenAICompatibleClient, config: PhotoRAGConfig) -> None:
        self.llm = llm
        self.config = config

    def rewrite(self, scene: SceneAnalysis) -> QueryPlan:
        retrieval_terms = build_retrieval_terms(scene)
        seed_queries = build_seed_queries(scene, retrieval_terms)
        try:
            raw = self.llm.chat(
                messages=[
                    {"role": "system", "content": QUERY_REWRITER_SYSTEM},
                    {
                        "role": "user",
                        "content": build_query_rewriter_prompt(
                            scene.to_dict(),
                            retrieval_terms=retrieval_terms,
                            seed_queries=seed_queries,
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=1200,
                force_json=True,
            )
            data = extract_json(raw)
            if not isinstance(data, dict):
                raise ValueError("Query 改写输出不是 JSON 对象。")
            plan = QueryPlan.from_dict(data)
            plan.queries = self._merge_queries(seed_queries, plan.queries)
            plan.filters = self._complete_filters(plan.filters, scene)
            if not plan.queries:
                raise ValueError("Query 改写未生成 queries。")
            return plan
        except Exception:
            if not self.config.allow_heuristic_fallback:
                raise
            fallback = heuristic_query_rewrite(scene)
            fallback.queries = self._merge_queries(seed_queries, fallback.queries)
            fallback.filters = self._complete_filters(fallback.filters, scene)
            return fallback

    @staticmethod
    def _merge_queries(seed_queries: list[str], model_queries: list[str]) -> list[str]:
        merged: list[str] = []
        seen: set[str] = set()
        for query in [*seed_queries, *model_queries]:
            text = query.strip()
            if not text or text in seen:
                continue
            seen.add(text)
            merged.append(text)
            if len(merged) >= 5:
                break
        return merged

    @staticmethod
    def _complete_filters(filters: dict, scene: SceneAnalysis) -> dict:
        completed = dict(filters)
        completed.setdefault("scene_type", scene.scene_type)
        completed.setdefault("lighting", scene.lighting)
        completed.setdefault("subject", scene.subject)
        completed.setdefault("effect_type", scene.desired_effect)
        if not completed.get("parameter_type"):
            completed["parameter_type"] = infer_parameter_types(scene)
        return completed
