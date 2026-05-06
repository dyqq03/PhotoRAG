#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenAI-compatible vision model wrapper for photo scene analysis."""

from __future__ import annotations

from pathlib import Path

from .config import PhotoRAGConfig
from .image_utils import image_to_data_url
from .llm_client import OpenAICompatibleClient
from .prompts import VISION_ANALYZER_SYSTEM, build_vision_analysis_prompt
from .schemas import ExifInfo, VisionAnalysis
from .utils import extract_json


class VisionAnalyzer:
    def __init__(self, llm: OpenAICompatibleClient, config: PhotoRAGConfig) -> None:
        self.llm = llm
        self.config = config

    def analyze(
        self,
        image_path: str | Path,
        user_goal: str = "",
        exif_info: ExifInfo | None = None,
    ) -> VisionAnalysis:
        if not self.config.enable_vision:
            return VisionAnalysis(enabled=False, error="视觉分析未启用。")
        if not self.config.vision_api_key:
            return VisionAnalysis(enabled=False, error="缺少 VISION_API_KEY，已跳过视觉模型分析。")

        try:
            prompt = "\n\n".join(
                [
                    VISION_ANALYZER_SYSTEM,
                    build_vision_analysis_prompt(
                        user_goal=user_goal,
                        exif_data=exif_info.to_dict() if exif_info else {},
                    ),
                ]
            )
            raw = self.llm.vision_chat(
                prompt=prompt,
                image_data_url=image_to_data_url(image_path),
                temperature=0.0,
                max_tokens=1400,
                force_json=True,
            )
            data = extract_json(raw)
            if not isinstance(data, dict):
                raise ValueError("视觉模型输出不是 JSON 对象。")
            return VisionAnalysis.from_dict(data, raw_text=raw)
        except Exception as exc:
            return VisionAnalysis(
                enabled=True,
                error=f"视觉分析失败：{type(exc).__name__}: {str(exc)[:240]}",
            )
