#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert retrieval hits into a compact prompt context."""

from __future__ import annotations

from .schemas import Evidence
from .utils import truncate


class EvidenceBuilder:
    def __init__(self, max_chars: int = 4800) -> None:
        self.max_chars = max_chars

    def build_context(self, evidences: list[Evidence]) -> str:
        if not evidences:
            return "未检索到可用证据。"

        blocks: list[str] = []
        total = 0
        for index, item in enumerate(evidences, start=1):
            urls = "；".join(item.source_urls[:2]) if item.source_urls else "unknown"
            parameters = ", ".join(item.parameter_type) if item.parameter_type else "unknown"
            effects = ", ".join(item.effect_type) if item.effect_type else "unknown"
            retrieval_sources = ", ".join(item.metadata.get("retrieval_sources") or []) or "unknown"
            block = (
                f"[E{index}] id={item.id}; score={item.final_score:.4f}; "
                f"tier={item.library_tier}; scene={item.scene_type}; lighting={item.lighting}; "
                f"parameters={parameters}; effects={effects}; retrieval={retrieval_sources}; "
                f"source={item.source_name}; urls={urls}\n"
                f"{item.content}"
            )
            block = truncate(block, 900)
            if total + len(block) > self.max_chars:
                break
            blocks.append(block)
            total += len(block)
        return "\n\n".join(blocks)
