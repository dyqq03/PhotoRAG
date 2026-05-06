#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Application service that wraps the existing PhotoRAG pipeline."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any

from fastapi import UploadFile


SCRIPTS_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = SCRIPTS_ROOT.parent
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from photorrag.pipeline import PhotoRAGPipeline
from photorrag.serialization import followup_result_from_dict, pipeline_result_from_dict

from scripts.backend.storage.sqlite_store import SQLiteStore


UPLOAD_DIR = PROJECT_ROOT / "data" / "uploaded_images"
ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class PhotoRAGService:
    def __init__(self, store: SQLiteStore | None = None, upload_dir: str | Path | None = None) -> None:
        self.store = store or SQLiteStore()
        self.upload_dir = Path(upload_dir or UPLOAD_DIR)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def analyze_text(self, text: str) -> dict[str, Any]:
        pipeline = PhotoRAGPipeline()
        result = pipeline.run(text)
        result_data = result.to_dict()
        session_id = self.store.save_session(
            input_type=result.input_mode,
            user_input=result.user_input,
            image_path=result.image_path,
            result=result_data,
        )
        return {
            "session_id": session_id,
            "input_type": result.input_mode,
            "result": result_data,
        }

    def analyze_image(self, user_goal: str, image: UploadFile) -> dict[str, Any]:
        image_path = self.save_upload(image)
        pipeline = PhotoRAGPipeline()
        result = pipeline.run_multimodal(user_input=user_goal, image_path=str(image_path))
        result_data = result.to_dict()
        session_id = self.store.save_session(
            input_type=result.input_mode,
            user_input=result.user_input,
            image_path=result.image_path,
            result=result_data,
        )
        return {
            "session_id": session_id,
            "input_type": result.input_mode,
            "result": result_data,
        }

    def run_followup(
        self,
        *,
        question: str,
        session_id: str | None = None,
        previous_result: dict[str, Any] | None = None,
        followup_history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if previous_result is None:
            if not session_id:
                raise ValueError("缺少 session_id 或 previous_result，无法生成追问。")
            session = self.store.get_session(session_id)
            if session is None:
                raise KeyError(f"session_id 不存在：{session_id}")
            previous_result = session["result"]

        previous = pipeline_result_from_dict(previous_result)
        history_data = followup_history
        if history_data is None and session_id:
            history_data = [item["response"] for item in self.store.list_followups(session_id)]
        history = [followup_result_from_dict(item) for item in (history_data or [])]

        pipeline = PhotoRAGPipeline()
        followup = pipeline.run_followup(question, previous, history)
        followup_data = followup.to_dict()
        if session_id:
            self.store.save_followup(
                session_id=session_id,
                question=question,
                response=followup_data,
            )
        return {
            "session_id": session_id or "",
            "followup": followup_data,
        }

    def save_upload(self, image: UploadFile) -> Path:
        suffix = Path(image.filename or "").suffix.lower()
        if suffix not in ALLOWED_IMAGE_SUFFIXES:
            suffix = ".jpg"
        target = self.upload_dir / f"{uuid.uuid4().hex}{suffix}"
        target.write_bytes(image.file.read())
        return target
