#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Utilities for uploaded image files and vision-model payloads."""

from __future__ import annotations

import base64
import mimetypes
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import uuid4


SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def save_uploaded_image(uploaded_file: Any, upload_dir: str | Path) -> Path:
    """Persist a Streamlit UploadedFile-like object under the workspace."""

    upload_root = Path(upload_dir)
    upload_root.mkdir(parents=True, exist_ok=True)
    suffix = Path(getattr(uploaded_file, "name", "")).suffix.lower()
    if suffix not in SUPPORTED_IMAGE_SUFFIXES:
        suffix = ".jpg"
    output_path = upload_root / f"{uuid4().hex}{suffix}"
    output_path.write_bytes(uploaded_file.getvalue())
    return output_path


def image_to_data_url(image_path: str | Path, max_side: int = 1280, quality: int = 86) -> str:
    """Return a compact data URL suitable for OpenAI-compatible vision APIs."""

    path = Path(image_path)
    try:
        from PIL import Image

        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((max_side, max_side))
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=quality, optimize=True)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"
