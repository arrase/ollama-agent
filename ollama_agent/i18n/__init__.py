"""Internationalization (i18n) support for ollama-agent."""

from __future__ import annotations

import json
import locale
import os
from collections.abc import Iterable
from importlib import resources
from typing import Any

SUPPORTED_LOCALES: tuple[str, ...] = (
    "en",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "zh",
    "ja",
    "ru",
    "hi",
    "ko",
    "ar",
    "tr",
    "pl",
    "nl",
    "uk",
)
DEFAULT_LOCALE = "en"
_POSIX_C_LOCALES: frozenset[str] = frozenset({"c", "posix"})

_current_locale: str = DEFAULT_LOCALE
_translations: dict[str, str] = {}


def _normalize_lang(raw: str) -> str:
    clean = raw.strip().split(".")[0].split("@")[0]
    return clean.split("_")[0].split("-")[0].lower()


def _first_supported_locale(candidates: Iterable[str]) -> str | None:
    for raw in candidates:
        code = _normalize_lang(raw)
        if code in _POSIX_C_LOCALES:
            return DEFAULT_LOCALE
        if code in SUPPORTED_LOCALES:
            return code
    return None


def detect_system_language() -> str:
    effective = next(
        (v for var in ("LC_ALL", "LC_MESSAGES", "LANG") if (v := os.environ.get(var, "").strip())),
        "",
    )
    if effective and _normalize_lang(effective) in _POSIX_C_LOCALES:
        return DEFAULT_LOCALE

    if language := [part for part in os.environ.get("LANGUAGE", "").split(":") if part.strip()]:
        return _first_supported_locale(language) or DEFAULT_LOCALE

    raw = effective or locale.getlocale()[0] or ""
    code = _normalize_lang(raw)
    return code if code in SUPPORTED_LOCALES else DEFAULT_LOCALE


def get_locale() -> str:
    """Return the currently active locale code."""
    return _current_locale


def set_locale(lang: str | None = None) -> None:
    global _current_locale, _translations
    target = _normalize_lang(lang) if lang is not None else detect_system_language()
    if target not in SUPPORTED_LOCALES:
        raise ValueError(f"Unsupported language: {lang}. Expected one of: {', '.join(SUPPORTED_LOCALES)}")

    translations: dict[str, str] = {}
    if target != DEFAULT_LOCALE:
        path = resources.files(__name__).joinpath("locales", f"{target}.json")
        translations = json.loads(path.read_text(encoding="utf-8"))

    _current_locale = target
    _translations = translations


def get_text(message: str, **kwargs: Any) -> str:
    text = _translations.get(message, message)
    return text.format(**kwargs) if kwargs else text


_ = get_text

__all__ = [
    "SUPPORTED_LOCALES",
    "_",
    "get_locale",
    "set_locale",
]
