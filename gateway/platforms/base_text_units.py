"""Text-budget truncation helpers: UTF-16 code units and custom-unit prefixes.

Split out of ``gateway/platforms/base.py`` (round 2c-1) to offset that file's line ratchet;
``base`` imports the four names back, so every existing
``from gateway.platforms.base import utf16_len``-style import (``run_topics``,
``run_turn_runner_approval_*``, ``helpers``, ``stream_consumer``, ``base_chunking`` and the
tests) keeps resolving. The functions use only builtins — nothing else moved.
"""

from __future__ import annotations


def utf16_len(s: str) -> int:
    """UTF-16 code units in *s* — Telegram's 4 096 limit counts those, so astral chars
    (emoji, CJK Ext B) cost **two** units although Python's ``len()`` counts one.

    Ported from nearai/ironclaw#2304 which discovered the same discrepancy in Rust's ``chars().count()``.
    """
    return len(s.encode("utf-16-le")) // 2


def _custom_unit_to_cp(s: str, budget: int, len_fn) -> int:
    """Largest codepoint offset *n* with ``len_fn(s[:n]) <= budget`` (binary search)."""
    if len_fn(s) <= budget:
        return len(s)
    lo, hi = 0, len(s)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len_fn(s[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def fit_prefix(text: str, budget: int, measure, suffix: str = "...") -> str:
    """``text``, or its longest prefix within ``budget`` ``measure`` units plus ``suffix`` (outside it)."""
    n = _custom_unit_to_cp(text, budget, measure)
    return text if n == len(text) else text[:n] + suffix


def _prefix_within_utf16_limit(s: str, limit: int) -> str:
    """Longest prefix of *s* with UTF-16 length ≤ *limit*; never splits a surrogate pair."""
    return s[:_custom_unit_to_cp(s, limit, utf16_len)]
