"""Small validators shared by the manifest and artifact serialisers.

The helpers keep the persistence code readable: each field is checked once,
rejecting booleans where an integer is expected and non-finite floats where a
real number is expected. Errors always name the offending field so a corrupt
manifest produces an actionable message instead of a traceback.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

_HEX_DIGITS = frozenset("0123456789abcdef")
"""Characters accepted in a lowercase SHA-256 hexadecimal digest."""


def _as_mapping(value: object, field: str) -> Mapping[object, object]:
    """Validate that ``value`` is a mapping and return it."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping.")
    return value


def _as_int(value: object, field: str) -> int:
    """Validate that ``value`` is an integer, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer.")
    return value


def _as_float(value: object, field: str) -> float:
    """Validate that ``value`` is a finite real number, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite.")
    return number


def _as_str(value: object, field: str) -> str:
    """Validate that ``value`` is a non-empty string."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string.")
    return value


def _as_optional_str(value: object, field: str) -> str | None:
    """Validate that ``value`` is ``None`` or a non-empty string."""
    if value is None:
        return None
    return _as_str(value, field)


def _as_sha256(value: object, field: str) -> str:
    """Validate that ``value`` is a lowercase SHA-256 hexadecimal digest."""
    digest = _as_str(value, field).lower()
    if len(digest) != 64 or any(char not in _HEX_DIGITS for char in digest):
        raise ValueError(
            f"{field} must be a 64-character hexadecimal SHA-256 digest."
        )
    return digest


def _as_string_map(value: object, field: str) -> dict[str, object]:
    """Validate that ``value`` is a mapping with non-empty string keys."""
    mapping = _as_mapping(value, field)
    result: dict[str, object] = {}
    for raw_key, item in mapping.items():
        key = _as_str(raw_key, f"{field} key")
        result[key] = item
    return result


def _json_safe(value: object) -> Any:
    """Convert sets and nested mappings into deterministic JSON values."""
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item)
            for key, item in sorted(
                value.items(),
                key=lambda pair: str(pair[0]),
            )
        }
    if isinstance(value, (set, frozenset)):
        return sorted((_json_safe(item) for item in value), key=str)
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
