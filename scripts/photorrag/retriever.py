#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hybrid retrieval: Milvus dense retrieval + local BM25 sparse retrieval."""

from __future__ import annotations

from typing import Any

from .bm25_retriever import BM25Retriever
from .config import PhotoRAGConfig
from .llm_client import OpenAICompatibleClient
from .metadata_filter import MetadataFilterPolicy, build_metadata_filter
from .schemas import Evidence, QueryPlan, SceneAnalysis

try:
    from pymilvus import Collection, connections
except ModuleNotFoundError:
    Collection = None
    connections = None


OUTPUT_FIELDS = [
    "id",
    "content",
    "category",
    "scene_type",
    "subject",
    "subject_motion",
    "lighting",
    "parameter_type",
    "parameter_type_text",
    "effect_type",
    "effect_type_text",
    "library_tier",
    "source_name",
    "source_level",
    "source_urls",
    "metadata",
]


class MilvusRetriever:
    def __init__(self, llm: OpenAICompatibleClient, config: PhotoRAGConfig) -> None:
        self.llm = llm
        self.config = config
        self._collection: Any | None = None
        self._bm25: BM25Retriever | None = None

    def _connect(self) -> Any:
        if Collection is None or connections is None:
            raise ModuleNotFoundError("未安装 pymilvus，请先执行：pip install pymilvus")
        if self._collection is None:
            connections.connect(
                alias="default",
                host=self.config.milvus_host,
                port=self.config.milvus_port,
            )
            self._collection = Collection(self.config.collection_name)
            self._collection.load()
        return self._collection

    def retrieve(self, query_plan: QueryPlan, scene: SceneAnalysis | None = None) -> list[Evidence]:
        if not query_plan.queries:
            return []

        collection = self._connect()
        vectors = self.llm.embed(query_plan.queries)
        metadata_filter = build_metadata_filter(query_plan, scene)
        core_hits = self._search_tier(
            collection=collection,
            queries=query_plan.queries,
            vectors=vectors,
            query_plan=query_plan,
            scene=scene,
            metadata_filter=metadata_filter,
            library_tier="core",
            limit=self.config.top_k_per_query,
        )

        if self.config.search_core_only:
            return self._filter_reliable(core_hits[: self.config.final_top_k])

        missing_params = self._missing_parameters(core_hits, query_plan)
        should_add_aux = bool(missing_params) or len(core_hits) < self.config.min_core_evidence
        aux_hits: list[Evidence] = []
        if should_add_aux:
            aux_candidates = self._search_tier(
                collection=collection,
                queries=query_plan.queries,
                vectors=vectors,
                query_plan=query_plan,
                scene=scene,
                metadata_filter=metadata_filter,
                library_tier="auxiliary",
                limit=self.config.aux_top_k_per_query,
            )
            aux_hits = self._select_auxiliary(aux_candidates, missing_params, scene)

        return self._filter_reliable(self._merge_core_and_aux(core_hits, aux_hits))

    def _search_tier(
        self,
        collection: Any,
        queries: list[str],
        vectors: list[list[float]],
        query_plan: QueryPlan,
        scene: SceneAnalysis | None,
        metadata_filter: MetadataFilterPolicy,
        library_tier: str,
        limit: int,
    ) -> list[Evidence]:
        dense_hits = self._search_dense_tier(
            collection=collection,
            queries=queries,
            vectors=vectors,
            query_plan=query_plan,
            scene=scene,
            metadata_filter=metadata_filter,
            library_tier=library_tier,
            limit=limit,
        )
        if not self.config.enable_bm25:
            return dense_hits

        sparse_limit = (
            self.config.bm25_top_k_per_query
            if library_tier == "core"
            else self.config.bm25_aux_top_k_per_query
        )
        sparse_hits = self._search_sparse_tier(
            queries=queries,
            query_plan=query_plan,
            scene=scene,
            metadata_filter=metadata_filter,
            library_tier=library_tier,
            limit=sparse_limit,
        )
        return self._merge_dense_sparse(dense_hits, sparse_hits)

    def _search_dense_tier(
        self,
        collection: Any,
        queries: list[str],
        vectors: list[list[float]],
        query_plan: QueryPlan,
        scene: SceneAnalysis | None,
        metadata_filter: MetadataFilterPolicy,
        library_tier: str,
        limit: int,
    ) -> list[Evidence]:
        search_params = {"metric_type": "COSINE", "params": {"ef": 64}}
        expr = metadata_filter.milvus_expr(library_tier, mode=self.config.metadata_filter_mode)
        by_id: dict[str, Evidence] = {}

        for query, vector in zip(queries, vectors):
            results = collection.search(
                data=[vector],
                anns_field="dense_vector",
                param=search_params,
                limit=limit,
                expr=expr,
                output_fields=OUTPUT_FIELDS,
            )
            for hit in results[0]:
                evidence = Evidence.from_entity(
                    entity=hit.entity,
                    score=float(hit.score),
                    matched_query=query,
                )
                evidence.metadata = dict(evidence.metadata)
                evidence.metadata["retrieval_sources"] = ["dense"]
                evidence.final_score = self._rescore(evidence, query_plan, scene, metadata_filter)
                previous = by_id.get(evidence.id)
                if previous is None or evidence.final_score > previous.final_score:
                    by_id[evidence.id] = evidence

        return sorted(by_id.values(), key=lambda item: item.final_score, reverse=True)

    def _search_sparse_tier(
        self,
        queries: list[str],
        query_plan: QueryPlan,
        scene: SceneAnalysis | None,
        metadata_filter: MetadataFilterPolicy,
        library_tier: str,
        limit: int,
    ) -> list[Evidence]:
        bm25 = self._get_bm25()
        hits = bm25.search(
            queries=queries,
            query_plan=query_plan,
            scene=scene,
            library_tier=library_tier,
            limit=limit,
            metadata_filter=metadata_filter,
            metadata_filter_mode=self.config.metadata_filter_mode,
        )
        for evidence in hits:
            evidence.final_score = self._rescore(evidence, query_plan, scene, metadata_filter)
        return hits

    def _get_bm25(self) -> BM25Retriever:
        if self._bm25 is None:
            self._bm25 = BM25Retriever(
                main_file=self.config.bm25_main_file,
                auxiliary_file=self.config.bm25_auxiliary_file,
            )
        return self._bm25

    def _merge_dense_sparse(self, dense_hits: list[Evidence], sparse_hits: list[Evidence]) -> list[Evidence]:
        by_id: dict[str, Evidence] = {}
        for item in dense_hits:
            by_id[item.id] = item

        for item in sparse_hits:
            previous = by_id.get(item.id)
            if previous is None:
                by_id[item.id] = item
                continue

            sources = set(previous.metadata.get("retrieval_sources") or [])
            sources.update(item.metadata.get("retrieval_sources") or [])
            previous.metadata["retrieval_sources"] = sorted(sources)
            previous.metadata["bm25_score"] = item.metadata.get("bm25_score")
            previous.final_score = max(previous.final_score, item.final_score) + self.config.hybrid_overlap_bonus
            previous.score = max(previous.score, item.score)
            if item.matched_query and item.matched_query not in previous.matched_query:
                previous.matched_query = " | ".join(part for part in [previous.matched_query, item.matched_query] if part)

        return sorted(by_id.values(), key=lambda evidence: evidence.final_score, reverse=True)

    def _missing_parameters(self, core_hits: list[Evidence], query_plan: QueryPlan) -> set[str]:
        expected_params = set(query_plan.filters.get("parameter_type") or [])
        if not expected_params:
            return set()
        covered: set[str] = set()
        for item in core_hits[: self.config.min_core_evidence]:
            covered.update(item.parameter_type)
        return expected_params - covered

    def _select_auxiliary(
        self,
        aux_candidates: list[Evidence],
        missing_params: set[str],
        scene: SceneAnalysis | None,
    ) -> list[Evidence]:
        selected: list[Evidence] = []
        for item in aux_candidates:
            if self._is_scene_conflict(item, scene):
                continue
            if missing_params and not missing_params.intersection(item.parameter_type):
                continue
            selected.append(item)
            if len(selected) >= self.config.max_aux_evidence:
                break

        if selected or missing_params:
            return selected

        # If core evidence was simply sparse, allow a tiny amount of scene-compatible auxiliary context.
        for item in aux_candidates:
            if self._is_scene_conflict(item, scene):
                continue
            selected.append(item)
            if len(selected) >= self.config.max_aux_evidence:
                break
        return selected

    def _merge_core_and_aux(self, core_hits: list[Evidence], aux_hits: list[Evidence]) -> list[Evidence]:
        seen = {item.id for item in core_hits}
        aux_selected: list[Evidence] = []
        for item in aux_hits:
            if item.id in seen:
                continue
            seen.add(item.id)
            aux_selected.append(item)
            if len(aux_selected) >= self.config.max_aux_evidence:
                break

        core_keep = max(0, self.config.final_top_k - len(aux_selected))
        merged = core_hits[:core_keep] + aux_selected
        return merged[: self.config.final_top_k]

    def _filter_reliable(self, evidences: list[Evidence]) -> list[Evidence]:
        return [
            item
            for item in evidences
            if item.final_score >= self.config.min_evidence_score
        ]

    def _rescore(
        self,
        evidence: Evidence,
        query_plan: QueryPlan,
        scene: SceneAnalysis | None,
        metadata_filter: MetadataFilterPolicy | None = None,
    ) -> float:
        score = evidence.score
        metadata_filter = metadata_filter or build_metadata_filter(query_plan, scene)

        if evidence.library_tier == "core":
            score += 0.10
        else:
            score -= 0.03

        if self.config.metadata_filter_mode != "off":
            score += metadata_filter.score_adjustment(evidence)
        return score

    @staticmethod
    def _scene_bonus(evidence: Evidence, scene_type: str) -> float:
        if not scene_type or scene_type in {"general", "unknown"}:
            return 0.0
        if evidence.scene_type == scene_type:
            return 0.16
        compatible: dict[str, set[str]] = {
            "night_portrait": {"low_light_portrait", "portrait", "low_light_handheld", "indoor_portrait"},
            "low_light_portrait": {"night_portrait", "portrait", "low_light_handheld", "indoor_portrait"},
            "daytime_portrait": {"portrait", "outdoor_portrait", "backlight_portrait"},
            "sports": {"indoor_sports", "wildlife", "pet"},
            "pet": {"sports", "wildlife"},
            "landscape": {"night_scene", "moving_water", "sunrise_sunset", "architecture"},
            "night_scene": {"landscape", "fireworks", "time_lapse"},
        }
        if evidence.scene_type in compatible.get(scene_type, set()):
            return 0.06
        return 0.0

    @staticmethod
    def _is_scene_conflict(evidence: Evidence, scene: SceneAnalysis | None) -> bool:
        if scene is None:
            return False
        if scene.scene_type not in {"night_portrait", "low_light_portrait", "portrait"}:
            return False
        if "motion_blur" in scene.desired_effect:
            return False

        conflict_scene_types = {"time_lapse", "moving_water", "fireworks"}
        if evidence.scene_type in conflict_scene_types:
            return True

        conflict_tokens = ["time_lapse", "light_trail", "moving_water", "fireworks"]
        if any(token in evidence.id for token in conflict_tokens):
            return True

        slow_shutter_words = ["光轨", "车流", "星轨", "延时", "长曝光", "B门", "30秒", "1秒 - 30秒"]
        return any(word in evidence.content for word in slow_shutter_words)
