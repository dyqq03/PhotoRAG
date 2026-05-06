#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Small parsing helpers used across the pipeline."""

from __future__ import annotations

import json
import re
from typing import Any


def normalize_str(value: Any, default: str = "unknown") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def normalize_list(value: Any) -> list[str]:
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    results: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        results.append(text)
    return results


def normalize_bool(value: Any, default: bool | str = "unknown") -> bool | str:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "是", "有", "手持"}:
        return True
    if text in {"false", "0", "no", "n", "否", "无"}:
        return False
    return default


def strip_code_fence(text: str) -> str:
    text = text.strip()
    fenced = re.match(r"^```(?:json|JSON)?\s*(.*?)\s*```$", text, flags=re.S)
    if fenced:
        return fenced.group(1).strip()
    return text


def extract_json(text: str) -> Any:
    """Extract the first JSON object or array from an LLM response."""

    cleaned = strip_code_fence(text)
    decoder = json.JSONDecoder()
    starts = [idx for idx, char in enumerate(cleaned) if char in "[{"]
    for start in starts:
        try:
            parsed, _ = decoder.raw_decode(cleaned[start:])
            return parsed
        except json.JSONDecodeError:
            continue
    raise ValueError(f"未能从模型输出中解析 JSON: {text[:300]}")


def to_pretty_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."
