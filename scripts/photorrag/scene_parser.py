#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""User question to structured photography scene."""

from __future__ import annotations

from .config import PhotoRAGConfig
from .heuristics import heuristic_scene_parse
from .llm_client import OpenAICompatibleClient
from .prompts import SCENE_PARSER_SYSTEM, build_scene_parser_prompt
from .schemas import SceneAnalysis
from .utils import extract_json


class SceneParser:
    def __init__(self, llm: OpenAICompatibleClient, config: PhotoRAGConfig) -> None:
        self.llm = llm
        self.config = config

    def parse(self, user_input: str) -> SceneAnalysis:
        try:
            raw = self.llm.chat(
                messages=[
                    {"role": "system", "content": SCENE_PARSER_SYSTEM},
                    {"role": "user", "content": build_scene_parser_prompt(user_input)},
                ],
                temperature=0.0,
                max_tokens=1200,
                force_json=True,
            )
            data = extract_json(raw)
            if not isinstance(data, dict):
                raise ValueError("场景解析输出不是 JSON 对象。")
            return SceneAnalysis.from_dict(data, raw_user_intent=user_input)
        except Exception:
            if not self.config.allow_heuristic_fallback:
                raise
            return heuristic_scene_parse(user_input)
