#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenAI-compatible chat and embedding client."""

from __future__ import annotations

import time
from typing import Any

import requests

from .config import PhotoRAGConfig


class OpenAICompatibleClient:
    """Tiny requests-based client for DashScope/OpenAI compatible endpoints."""

    def __init__(self, config: PhotoRAGConfig) -> None:
        self.config = config
        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json", "Connection": "close"})

    def _post_with_retry(
        self,
        url: str,
        payload: dict[str, Any],
        api_key: str,
        timeout: int,
    ) -> dict[str, Any]:
        if not api_key:
            raise ValueError("缺少 API Key。")

        last_error: Exception | None = None
        headers = {"Authorization": f"Bearer {api_key}"}
        for attempt in range(1, self.config.max_retries + 1):
            try:
                response = self._session.post(url, json=payload, headers=headers, timeout=timeout)
                if response.status_code >= 400:
                    body = response.text.strip()
                    if len(body) > 800:
                        body = body[:800] + "..."
                    raise RuntimeError(f"HTTP {response.status_code}; endpoint={url}; response={body}")
                return response.json()
            except Exception as exc:
                last_error = exc
                if attempt >= self.config.max_retries:
                    break
                if self.config.retry_wait > 0:
                    time.sleep(self.config.retry_wait)

        assert last_error is not None
        raise last_error

    def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int = 1800,
        force_json: bool = False,
    ) -> str:
        self.config.ensure_chat_ready()
        endpoint = self.config.llm_base_url.rstrip("/") + "/chat/completions"
        payload: dict[str, Any] = {
            "model": self.config.llm_model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
        }
        if force_json and self.config.use_response_format:
            payload["response_format"] = {"type": "json_object"}

        data = self._post_with_retry(
            endpoint,
            payload,
            api_key=self.config.llm_api_key,
            timeout=self.config.request_timeout,
        )
        choices = data.get("choices")
        if not choices:
            raise ValueError(f"Chat 响应缺少 choices: {data}")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError(f"Chat 响应缺少 message.content: {data}")
        return content

    def vision_chat(
        self,
        prompt: str,
        image_data_url: str,
        temperature: float | None = None,
        max_tokens: int = 1400,
        force_json: bool = False,
    ) -> str:
        self.config.ensure_vision_ready()
        endpoint = self.config.vision_base_url.rstrip("/") + "/chat/completions"
        payload: dict[str, Any] = {
            "model": self.config.vision_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                }
            ],
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
        }
        if force_json and self.config.use_response_format:
            payload["response_format"] = {"type": "json_object"}

        data = self._post_with_retry(
            endpoint,
            payload,
            api_key=self.config.vision_api_key,
            timeout=self.config.request_timeout,
        )
        choices = data.get("choices")
        if not choices:
            raise ValueError(f"Vision 响应缺少 choices: {data}")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError(f"Vision 响应缺少 message.content: {data}")
        return content

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.config.ensure_embedding_ready()
        endpoint = self.config.embedding_base_url.rstrip("/") + "/embeddings"
        payload = {"model": self.config.embedding_model, "input": texts}
        data = self._post_with_retry(
            endpoint,
            payload,
            api_key=self.config.embedding_api_key,
            timeout=self.config.request_timeout,
        )
        embeddings_data = data.get("data")
        if not isinstance(embeddings_data, list):
            raise ValueError(f"Embedding 响应缺少 data 数组: {data}")
        embeddings_data = sorted(embeddings_data, key=lambda item: item.get("index", 0))

        vectors: list[list[float]] = []
        for item in embeddings_data:
            embedding = item.get("embedding")
            if not isinstance(embedding, list):
                raise ValueError(f"Embedding 响应中存在非法 embedding: {item}")
            vectors.append([float(value) for value in embedding])

        if len(vectors) != len(texts):
            raise ValueError(f"Embedding 数量不匹配，输入 {len(texts)}，返回 {len(vectors)}")
        return vectors
