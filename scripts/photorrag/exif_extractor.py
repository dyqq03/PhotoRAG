#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract and normalize camera EXIF parameters from uploaded photos."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .parameter_parser import format_shutter
from .schemas import ExifInfo


IMPORTANT_FIELDS = ["focal_length", "aperture", "shutter_speed", "iso"]


class ExifExtractor:
    def extract(self, image_path: str | Path) -> ExifInfo:
        path = Path(image_path)
        warnings: list[str] = []

        try:
            from PIL import ExifTags, Image
        except Exception as exc:
            return ExifInfo(
                has_exif=False,
                missing_fields=IMPORTANT_FIELDS.copy(),
                warnings=[f"Pillow 不可用，无法读取 EXIF：{type(exc).__name__}: {exc}"],
            )

        try:
            with Image.open(path) as image:
                width, height = image.size
                exif = image.getexif()
                if not exif:
                    return ExifInfo(
                        image_width=width,
                        image_height=height,
                        has_exif=False,
                        missing_fields=IMPORTANT_FIELDS.copy(),
                        warnings=["未读取到 EXIF，可能是截图、压缩图或平台清除了拍摄参数。"],
                    )

                tags = {
                    ExifTags.TAGS.get(tag_id, str(tag_id)): value
                    for tag_id, value in exif.items()
                }
                data = self._build_info(tags, width, height)
                data["has_exif"] = True
                data["missing_fields"] = [
                    field for field in IMPORTANT_FIELDS if data.get(field, "unknown") == "unknown"
                ]
                return ExifInfo.from_dict(data)
        except Exception as exc:
            warnings.append(f"EXIF 解析失败：{type(exc).__name__}: {exc}")
            return ExifInfo(
                has_exif=False,
                missing_fields=IMPORTANT_FIELDS.copy(),
                warnings=warnings,
            )

    def _build_info(self, tags: dict[str, Any], width: int, height: int) -> dict[str, Any]:
        make = _clean_text(tags.get("Make"))
        model = _clean_text(tags.get("Model"))
        camera_model = _join_camera_model(make, model)
        lens_model = _clean_text(tags.get("LensModel") or tags.get("LensSpecification"))

        focal_length = _format_focal_length(tags.get("FocalLength"))
        focal_length_35mm = _format_focal_length(tags.get("FocalLengthIn35mmFilm"))
        aperture = _format_aperture(tags.get("FNumber") or tags.get("ApertureValue"))
        shutter_speed = _format_shutter_value(tags.get("ExposureTime"))
        iso = _format_iso(tags.get("ISOSpeedRatings") or tags.get("PhotographicSensitivity"))

        return {
            "camera_model": camera_model,
            "lens_model": lens_model,
            "focal_length": focal_length,
            "focal_length_35mm": focal_length_35mm,
            "aperture": aperture,
            "shutter_speed": shutter_speed,
            "iso": iso,
            "exposure_compensation": _format_ev(tags.get("ExposureBiasValue")),
            "white_balance": _white_balance_label(tags.get("WhiteBalance")),
            "flash": _flash_label(tags.get("Flash")),
            "metering_mode": _metering_label(tags.get("MeteringMode")),
            "datetime_original": _clean_text(tags.get("DateTimeOriginal")),
            "image_width": width,
            "image_height": height,
        }


def _clean_text(value: Any, default: str = "unknown") -> str:
    if value is None:
        return default
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8", errors="ignore")
        except Exception:
            return default
    text = str(value).strip().strip("\x00")
    return text or default


def _join_camera_model(make: str, model: str) -> str:
    if make == "unknown" and model == "unknown":
        return "unknown"
    if make == "unknown":
        return model
    if model == "unknown":
        return make
    if make.lower() in model.lower():
        return model
    return f"{make} {model}".strip()


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and all(isinstance(item, (int, float)) for item in value):
            denominator = float(value[1])
            return float(value[0]) / denominator if denominator else None
        if value:
            return _to_float(value[0])
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        denominator = float(value.denominator)
        return float(value.numerator) / denominator if denominator else None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_number(value: float) -> str:
    if abs(value - round(value)) < 0.05:
        return str(int(round(value)))
    return f"{value:.1f}".rstrip("0").rstrip(".")


def _format_focal_length(value: Any) -> str:
    number = _to_float(value)
    if not number:
        return "unknown"
    return f"{_format_number(number)}mm"


def _format_aperture(value: Any) -> str:
    number = _to_float(value)
    if not number:
        return "unknown"
    return f"f/{_format_number(number)}"


def _format_shutter_value(value: Any) -> str:
    seconds = _to_float(value)
    if not seconds:
        return "unknown"
    return format_shutter(seconds)


def _format_iso(value: Any) -> int | str:
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    number = _to_float(value)
    if not number:
        return "unknown"
    return int(round(number))


def _format_ev(value: Any) -> str:
    number = _to_float(value)
    if number is None:
        return "unknown"
    sign = "+" if number > 0 else ""
    return f"{sign}{_format_number(number)}EV"


def _white_balance_label(value: Any) -> str:
    if value is None:
        return "unknown"
    try:
        code = int(value)
    except (TypeError, ValueError):
        return _clean_text(value)
    return {0: "Auto", 1: "Manual"}.get(code, str(code))


def _flash_label(value: Any) -> str:
    if value is None:
        return "unknown"
    try:
        code = int(value)
    except (TypeError, ValueError):
        return _clean_text(value)
    return "Fired" if code & 1 else "Off"


def _metering_label(value: Any) -> str:
    if value is None:
        return "unknown"
    try:
        code = int(value)
    except (TypeError, ValueError):
        return _clean_text(value)
    labels = {
        0: "Unknown",
        1: "Average",
        2: "Center-weighted",
        3: "Spot",
        4: "Multi-spot",
        5: "Pattern",
        6: "Partial",
    }
    return labels.get(code, str(code))
