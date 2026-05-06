#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local BM25 sparse retrieval for PhotoRAG.

这一版 BM25 不依赖外部服务，也不需要把稀疏向量写入 Milvus。它直接读取项目根目录下
的 JSONL 知识库文件，在内存里建立一个轻量倒排索引。

为什么要单独做这个模块：
1. Dense retrieval 擅长语义相似，例如“夜晚街边拍人”可以召回“夜景人像”。
2. BM25 擅长精确词，例如 ``f/1.8``、``1/125s``、``ISO 3200``、``AF-C``。
3. 后续如果要换成 Elasticsearch / OpenSearch / Milvus sparse vector，只需要替换这里。
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .query_terms import EFFECT_TERMS, LIGHTING_TERMS, PARAMETER_TERMS, SCENE_TERMS, SUBJECT_TERMS
from .schemas import Evidence, QueryPlan, SceneAnalysis
from .utils import normalize_list, normalize_str


PARAMETER_PATTERN = re.compile(
    r"""
    f/\d+(?:\.\d+)?|
    iso\s*\d+|
    \d+(?:\.\d+)?\s*mm|
    1/\d+\s*s?|
    \d+(?:\.\d+)?\s*(?:s|秒|k|ev)|
    af-[cs]|
    afc|afs
    """,
    flags=re.I | re.X,
)
LATIN_PATTERN = re.compile(r"[a-zA-Z][a-zA-Z0-9_+\-./]*")
CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]+")

DOMAIN_TERMS = sorted(
    {
        "光圈",
        "大光圈",
        "快门",
        "快门速度",
        "安全快门",
        "感光度",
        "白平衡",
        "色温",
        "曝光补偿",
        "点测光",
        "测光",
        "对焦",
        "眼部对焦",
        "人眼识别",
        "AF-C",
        "AF-S",
        "闪光灯",
        "补光",
        "慢速同步",
        "焦距",
        "三脚架",
        "防抖",
        "背景虚化",
        "浅景深",
        "焦外",
        "电影感",
        "低噪点",
        "噪点",
        "过曝",
        "欠曝",
        "高光",
        "逆光",
        "弱光",
        "暗光",
        "霓虹",
        "夜景人像",
        "人像",
        "风景",
        "宠物",
        "运动",
        "演唱会",
        "舞台",
        "长曝光",
        "光轨",
        "车轨",
        "星轨",
        "B门",
    },
    key=len,
    reverse=True,
)


@dataclass(slots=True)
class BM25Document:
    evidence: Evidence
    token_counts: Counter[str]
    length: int


class BM25Retriever:
    """A small BM25 retriever over local JSONL knowledge files."""

    def __init__(self, main_file: str | Path, auxiliary_file: str | Path, k1: float = 1.5, b: float = 0.75) -> None:
        self.main_file = Path(main_file)
        self.auxiliary_file = Path(auxiliary_file)
        self.k1 = k1
        self.b = b
        self._documents_by_tier: dict[str, list[BM25Document]] = {}
        self._doc_freq_by_tier: dict[str, Counter[str]] = {}
        self._avg_len_by_tier: dict[str, float] = {}
        self._loaded = False

    def search(
        self,
        queries: list[str],
        query_plan: QueryPlan,
        scene: SceneAnalysis | None,
        library_tier: str,
        limit: int,
        metadata_filter: Any | None = None,
        metadata_filter_mode: str = "soft",
    ) -> list[Evidence]:
        """Search one library tier and return normalized BM25 evidences."""

        self._ensure_loaded()
        documents = self._documents_by_tier.get(library_tier, [])
        if not queries or not documents:
            return []

        by_id: dict[str, tuple[Evidence, float]] = {}
        for query in queries:
            query_tokens = tokenize(" ".join([query, self._filter_terms(query_plan, scene)]))
            if not query_tokens:
                continue
            query_weights = Counter(query_tokens)
            scored = self._score_documents(
                query_weights,
                documents,
                library_tier,
                metadata_filter=metadata_filter,
                metadata_filter_mode=metadata_filter_mode,
            )
            for evidence, raw_score in scored[:limit]:
                if raw_score <= 0:
                    continue
                normalized = raw_score / (raw_score + 1.0)
                candidate = self._clone_evidence(evidence)
                candidate.score = normalized
                candidate.final_score = normalized
                candidate.matched_query = query
                candidate.metadata = dict(candidate.metadata)
                candidate.metadata["retrieval_sources"] = ["bm25"]
                candidate.metadata["bm25_score"] = raw_score
                previous = by_id.get(candidate.id)
                if previous is None or raw_score > previous[1]:
                    by_id[candidate.id] = (candidate, raw_score)

        return [
            item[0]
            for item in sorted(by_id.values(), key=lambda pair: pair[1], reverse=True)
        ]

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        records = [
            *self._read_records(self.main_file, "core"),
            *self._read_records(self.auxiliary_file, "auxiliary"),
        ]
        by_tier: dict[str, list[BM25Document]] = defaultdict(list)
        for record in records:
            evidence = evidence_from_record(record)
            tokens = tokenize(build_search_text(record))
            if not tokens:
                continue
            by_tier[evidence.library_tier].append(
                BM25Document(
                    evidence=evidence,
                    token_counts=Counter(tokens),
                    length=len(tokens),
                )
            )

        for tier, documents in by_tier.items():
            doc_freq: Counter[str] = Counter()
            for document in documents:
                doc_freq.update(document.token_counts.keys())
            self._documents_by_tier[tier] = documents
            self._doc_freq_by_tier[tier] = doc_freq
            self._avg_len_by_tier[tier] = sum(doc.length for doc in documents) / max(1, len(documents))
        self._loaded = True

    @staticmethod
    def _read_records(file_path: Path, default_tier: str) -> list[dict[str, Any]]:
        if not file_path.exists():
            return []

        records: list[dict[str, Any]] = []
        for line in file_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            record.setdefault("library_tier", default_tier)
            records.append(record)
        return records

    def _score_documents(
        self,
        query_weights: Counter[str],
        documents: list[BM25Document],
        library_tier: str,
        metadata_filter: Any | None = None,
        metadata_filter_mode: str = "soft",
    ) -> list[tuple[Evidence, float]]:
        total_docs = len(documents)
        doc_freq = self._doc_freq_by_tier.get(library_tier, Counter())
        avg_len = self._avg_len_by_tier.get(library_tier, 1.0) or 1.0
        scored: list[tuple[Evidence, float]] = []

        for document in documents:
            if metadata_filter_mode == "hard" and metadata_filter is not None:
                if not metadata_filter.hard_allows(document.evidence):
                    continue
            score = 0.0
            length_norm = 1.0 - self.b + self.b * document.length / avg_len
            for token, query_count in query_weights.items():
                freq = document.token_counts.get(token, 0)
                if freq <= 0:
                    continue
                df = doc_freq.get(token, 0)
                idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
                numerator = freq * (self.k1 + 1.0)
                denominator = freq + self.k1 * length_norm
                score += idf * numerator / denominator * min(2, query_count)
            if score > 0:
                scored.append((document.evidence, score))

        return sorted(scored, key=lambda item: item[1], reverse=True)

    @staticmethod
    def _filter_terms(query_plan: QueryPlan, scene: SceneAnalysis | None) -> str:
        terms: list[str] = []
        filters = query_plan.filters
        scene_type = filters.get("scene_type") or (scene.scene_type if scene else "")
        lighting = filters.get("lighting") or (scene.lighting if scene else "")
        subject = filters.get("subject") or (scene.subject if scene else "")
        effects = filters.get("effect_type") or (scene.desired_effect if scene else [])
        parameters = filters.get("parameter_type") or []

        terms.extend(SCENE_TERMS.get(scene_type, []))
        terms.extend(LIGHTING_TERMS.get(lighting, []))
        terms.extend(SUBJECT_TERMS.get(subject, []))
        for effect in effects:
            terms.extend(EFFECT_TERMS.get(effect, []))
        for parameter in parameters:
            terms.extend(PARAMETER_TERMS.get(parameter, []))
        return " ".join(terms)

    @staticmethod
    def _clone_evidence(evidence: Evidence) -> Evidence:
        return Evidence(
            id=evidence.id,
            content=evidence.content,
            score=evidence.score,
            final_score=evidence.final_score,
            matched_query=evidence.matched_query,
            category=evidence.category,
            scene_type=evidence.scene_type,
            subject=evidence.subject,
            subject_motion=evidence.subject_motion,
            lighting=evidence.lighting,
            parameter_type=list(evidence.parameter_type),
            effect_type=list(evidence.effect_type),
            library_tier=evidence.library_tier,
            source_name=evidence.source_name,
            source_level=evidence.source_level,
            source_urls=list(evidence.source_urls),
            metadata=dict(evidence.metadata),
        )


def evidence_from_record(record: dict[str, Any]) -> Evidence:
    source_names = normalize_list(record.get("source_names") or record.get("source_name"))
    source_urls = normalize_list(record.get("source_urls") or record.get("source_url"))
    source_levels = normalize_list(record.get("source_levels") or record.get("source_level"))
    return Evidence(
        id=normalize_str(record.get("id"), ""),
        content=normalize_str(record.get("content"), ""),
        category=normalize_str(record.get("category"), ""),
        scene_type=normalize_str(record.get("scene_type"), ""),
        subject=normalize_str(record.get("subject"), ""),
        subject_motion=normalize_str(record.get("subject_motion"), ""),
        lighting=normalize_str(record.get("lighting"), ""),
        parameter_type=normalize_list(record.get("parameter_type")),
        effect_type=normalize_list(record.get("effect_type")),
        library_tier=normalize_str(record.get("library_tier"), ""),
        source_name=", ".join(source_names),
        source_level=", ".join(source_levels),
        source_urls=source_urls,
        metadata={
            "difficulty": record.get("difficulty", ""),
            "source_ids": normalize_list(record.get("source_ids") or record.get("raw_id")),
            "retrieval_sources": ["bm25"],
        },
    )


def build_search_text(record: dict[str, Any]) -> str:
    """Build a searchable text with both content and Chinese metadata aliases."""

    parts = [
        record.get("id", ""),
        record.get("category", ""),
        record.get("scene_type", ""),
        record.get("subject", ""),
        record.get("subject_motion", ""),
        record.get("lighting", ""),
        record.get("difficulty", ""),
        record.get("content", ""),
        " ".join(normalize_list(record.get("source_names") or record.get("source_name"))),
    ]

    scene_type = normalize_str(record.get("scene_type"), "")
    lighting = normalize_str(record.get("lighting"), "")
    subject = normalize_str(record.get("subject"), "")
    parts.extend(SCENE_TERMS.get(scene_type, []))
    parts.extend(LIGHTING_TERMS.get(lighting, []))
    parts.extend(SUBJECT_TERMS.get(subject, []))
    for effect in normalize_list(record.get("effect_type")):
        parts.extend(EFFECT_TERMS.get(effect, []))
    for parameter in normalize_list(record.get("parameter_type")):
        parts.extend(PARAMETER_TERMS.get(parameter, []))

    return " ".join(str(part) for part in parts if part)


def tokenize(text: str) -> list[str]:
    """Tokenize Chinese photography text for BM25.

    没有引入 jieba，是为了让项目依赖保持轻量。这里组合三类 token：
    - 参数/型号类精确 token：``f/1.8``、``ISO 3200``、``1/125s``、``50mm``；
    - 摄影领域词：``背景虚化``、``安全快门``、``眼部对焦``；
    - 中文 bigram：兜底覆盖未进入领域词表的中文表达。
    """

    lowered = text.lower()
    tokens: list[str] = []
    tokens.extend(_normalize_parameter_token(match.group(0)) for match in PARAMETER_PATTERN.finditer(lowered))
    tokens.extend(match.group(0).lower() for match in LATIN_PATTERN.finditer(lowered))

    for term in DOMAIN_TERMS:
        if term.lower() in lowered:
            tokens.append(term.lower())

    for match in CJK_PATTERN.finditer(text):
        segment = match.group(0)
        if len(segment) == 1:
            tokens.append(segment)
            continue
        tokens.extend(segment[index : index + 2] for index in range(len(segment) - 1))

    return [token for token in tokens if token]


def _normalize_parameter_token(token: str) -> str:
    return re.sub(r"\s+", "", token.lower())
