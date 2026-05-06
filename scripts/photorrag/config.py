#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime configuration for the PhotoRAG text pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(slots=True)
class PhotoRAGConfig:
    """Central place for environment-driven settings.

    The defaults intentionally match scripts/data_processing/ingest_to_milvus.py.
    """

    llm_api_key: str = os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    llm_base_url: str = os.getenv("LLM_BASE_URL", os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL))
    llm_model: str = os.getenv("LLM_MODEL", "qwen-plus")

    vision_api_key: str = os.getenv(
        "VISION_API_KEY",
        os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", "")),
    )
    vision_base_url: str = os.getenv(
        "VISION_BASE_URL",
        os.getenv("LLM_BASE_URL", os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL)),
    )
    vision_model: str = os.getenv("VISION_MODEL", "qwen-vl-plus")
    enable_vision: bool = _env_bool("PHOTORAG_ENABLE_VISION", True)

    embedding_api_key: str = os.getenv(
        "EMBEDDING_API_KEY",
        os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", "")),
    )
    embedding_base_url: str = os.getenv(
        "EMBEDDING_BASE_URL",
        os.getenv("LLM_BASE_URL", os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL)),
    )
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")

    milvus_host: str = os.getenv("MILVUS_HOST", "127.0.0.1")
    milvus_port: str = os.getenv("MILVUS_PORT", "19530")
    collection_name: str = os.getenv("MILVUS_COLLECTION", "photography_knowledge")

    request_timeout: int = int(os.getenv("PHOTORAG_REQUEST_TIMEOUT", "120"))
    max_retries: int = int(os.getenv("PHOTORAG_MAX_RETRIES", "3"))
    retry_wait: float = float(os.getenv("PHOTORAG_RETRY_WAIT", "2.0"))

    top_k_per_query: int = int(os.getenv("PHOTORAG_TOP_K_PER_QUERY", "8"))
    aux_top_k_per_query: int = int(os.getenv("PHOTORAG_AUX_TOP_K_PER_QUERY", "4"))
    bm25_top_k_per_query: int = int(os.getenv("PHOTORAG_BM25_TOP_K_PER_QUERY", "8"))
    bm25_aux_top_k_per_query: int = int(os.getenv("PHOTORAG_BM25_AUX_TOP_K_PER_QUERY", "4"))
    final_top_k: int = int(os.getenv("PHOTORAG_FINAL_TOP_K", "8"))
    min_core_evidence: int = int(os.getenv("PHOTORAG_MIN_CORE_EVIDENCE", "5"))
    max_aux_evidence: int = int(os.getenv("PHOTORAG_MAX_AUX_EVIDENCE", "2"))
    min_evidence_score: float = float(os.getenv("PHOTORAG_MIN_EVIDENCE_SCORE", "0.70"))
    evidence_max_chars: int = int(os.getenv("PHOTORAG_EVIDENCE_MAX_CHARS", "4800"))
    temperature: float = float(os.getenv("PHOTORAG_TEMPERATURE", "0.2"))

    use_response_format: bool = _env_bool("PHOTORAG_USE_RESPONSE_FORMAT", False)
    enable_bm25: bool = _env_bool("PHOTORAG_ENABLE_BM25", True)
    metadata_filter_mode: str = os.getenv("PHOTORAG_METADATA_FILTER_MODE", "soft").strip().lower()
    bm25_main_file: str = os.getenv(
        "PHOTORAG_BM25_MAIN_FILE",
        str(PROJECT_ROOT / "photography_knowledge_main.jsonl"),
    )
    bm25_auxiliary_file: str = os.getenv(
        "PHOTORAG_BM25_AUXILIARY_FILE",
        str(PROJECT_ROOT / "photography_knowledge_auxiliary.jsonl"),
    )
    hybrid_overlap_bonus: float = float(os.getenv("PHOTORAG_HYBRID_OVERLAP_BONUS", "0.08"))
    search_core_only: bool = _env_bool("PHOTORAG_SEARCH_CORE_ONLY", False)
    allow_heuristic_fallback: bool = _env_bool("PHOTORAG_ALLOW_HEURISTIC_FALLBACK", True)
    allow_model_only_fallback: bool = _env_bool("PHOTORAG_ALLOW_MODEL_ONLY_FALLBACK", True)

    def ensure_chat_ready(self) -> None:
        if not self.llm_api_key:
            raise ValueError("缺少 LLM_API_KEY 或 OPENAI_API_KEY，无法调用文本 LLM。")

    def ensure_embedding_ready(self) -> None:
        if not self.embedding_api_key:
            raise ValueError("缺少 EMBEDDING_API_KEY、LLM_API_KEY 或 OPENAI_API_KEY，无法生成检索向量。")

    def ensure_vision_ready(self) -> None:
        if not self.enable_vision:
            raise ValueError("视觉分析未启用。")
        if not self.vision_api_key:
            raise ValueError("缺少 VISION_API_KEY、LLM_API_KEY 或 OPENAI_API_KEY，无法调用视觉模型。")
