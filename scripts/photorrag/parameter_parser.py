#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parse comparable camera parameter values from rule text and LLM output."""

from __future__ import annotations

import math
import re


_FRACTION_RE = re.compile(r"(?<!\d)(\d+)\s*/\s*(\d+)\s*(?:s|秒)?", flags=re.I)
_SECONDS_RE = re.compile(r"(?<![/\d])(\d+(?:\.\d+)?)\s*(?:s|秒)", flags=re.I)
_FOCAL_LENGTH_RE = re.compile(r"(\d+(?:\.\d+)?)\s*mm", flags=re.I)
_APERTURE_RE = re.compile(r"f\s*/\s*(\d+(?:\.\d+)?)", flags=re.I)
_ISO_RE = re.compile(r"(?:iso\s*)?(\d{2,5})(?=\s*(?:~|～|-|到|以上|以下|$|，|,|。))", flags=re.I)


def parse_focal_length_mm(text: str) -> float | None:
    """Return the first focal length in millimeters from free text."""

    match = _FOCAL_LENGTH_RE.search(text or "")
    if not match:
        return None
    return float(match.group(1))


def extract_shutter_seconds(text: str) -> list[float]:
    """Extract all shutter values from text as seconds.

    Fractions such as ``1/125s`` become ``0.008``. Whole second values such as
    ``5s`` or ``2秒`` are also supported. The parser intentionally stays small:
    it only handles values that appear in our rules and generated parameter
    tables.
    """

    text = text or ""
    values: list[float] = []
    spans: list[tuple[int, int]] = []

    for match in _FRACTION_RE.finditer(text):
        numerator = float(match.group(1))
        denominator = float(match.group(2))
        if denominator:
            values.append(numerator / denominator)
            spans.append(match.span())

    for match in _SECONDS_RE.finditer(text):
        start, end = match.span()
        if any(start >= old_start and end <= old_end for old_start, old_end in spans):
            continue
        values.append(float(match.group(1)))

    return values


def slowest_shutter_seconds(text: str) -> float | None:
    values = extract_shutter_seconds(text)
    return max(values) if values else None


def fastest_shutter_seconds(text: str) -> float | None:
    values = extract_shutter_seconds(text)
    return min(values) if values else None


def format_shutter(seconds: float) -> str:
    """Format seconds as a familiar shutter label."""

    if seconds <= 0:
        return "unknown"
    if seconds >= 1:
        if math.isclose(seconds, round(seconds), rel_tol=0.01, abs_tol=0.01):
            return f"{int(round(seconds))}s"
        return f"{seconds:.1f}".rstrip("0").rstrip(".") + "s"
    denominator = round(1 / seconds)
    return f"1/{denominator}s"


def parse_aperture_numbers(text: str) -> list[float]:
    return [float(match.group(1)) for match in _APERTURE_RE.finditer(text or "")]


def parse_iso_values(text: str) -> list[int]:
    values: list[int] = []
    for match in _ISO_RE.finditer((text or "").lower()):
        value = int(match.group(1))
        if 50 <= value <= 102400:
            values.append(value)
    return values


def has_long_exposure_intent(text: str) -> bool:
    return any(
        token in (text or "")
        for token in ["长曝光", "慢门", "车流", "光轨", "星轨", "流水", "丝绢", "拖影", "轨迹"]
    )
