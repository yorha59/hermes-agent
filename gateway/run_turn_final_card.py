"""Feishu final-only card turn wiring (``FEISHU_FINAL_ONLY_CARD``, default off).

One quiet opt-in per Feishu *turn*: while the agent works the chat shows nothing (no
tool-progress bubbles, interim commentary, thinking, live status, long-running heartbeats
or stream previews — the quieting only ever turns surfaces OFF, so every existing
disabled-progress / visibility / safety gate stays in force). When the turn ends, the
gateway stamps a SAFE per-turn activity snapshot (tool category counts + elapsed seconds)
onto the result and hands it to the adapter through the event object, so the adapter's
final send can fold it into a default-collapsed panel (plugins/platforms/feishu/
final_only_card.py owns the card).

The snapshot is category-level by construction: raw tool names, arguments, outputs,
commands, reasoning and interim prose are never recorded, so nothing downstream can leak
them. Per-turn isolation: the recorder lives on the ``TurnContext``; no chat- or
session-scoped state is shared between turns.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from typing import Any

from gateway.config import Platform
from utils import env_var_enabled

# Activity category rules: (key, exact names, name prefixes) in match order. The keys are
# stable identifiers — the user-facing Chinese labels live in the Feishu plugin. Matched on
# the tool NAME only; the preview/args are deliberately never read.
_CATEGORY_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("terminal", ("terminal", "read_terminal", "close_terminal", "execute_code", "process_manage"), ()),
    ("web", ("web_search", "web_extract", "fetch"), ("web", "browser", "computer")),
    ("files", ("read_file", "write_file", "edit_file", "list_files"), ("read", "write", "edit", "file", "glob", "grep")),
    ("feishu", (), ("feishu", "lark")),
    ("delegate", ("delegate_task",), ("delegate", "subagent")),
)
# Bounded by construction: one line per key above plus the generic bucket.
_MAX_CATEGORIES = 8
# Interactive prompts render through their own surfaces (approval cards, clarify cards);
# "_thinking" is assistant scratch text, not an action. Neither counts as tool activity.
_UNCOUNTED_TOOLS = frozenset({"clarify", "_thinking"})


def classify_tool_name(tool_name: Any) -> str:
    """Map a tool name onto its activity category key (``""`` = do not count)."""
    name = str(tool_name or "").strip().lower()
    if not name or name in _UNCOUNTED_TOOLS:
        return ""
    for key, exact, _prefixes in _CATEGORY_RULES:
        if name in exact:
            return key
    for key, _exact, prefixes in _CATEGORY_RULES:
        if any(name.startswith(prefix) for prefix in prefixes):
            return key
    return "other"


class TurnFinalCardRecorder:
    """Thread-safe, per-turn tally of tool categories; ``snapshot()`` is its only output.

    ``note_tool_started`` fires on the agent's worker thread, the snapshot is taken on the
    executor thread after ``run_conversation`` returns — the lock keeps the counts coherent.
    """

    __slots__ = ("_categories", "_lock", "_started")

    def __init__(self) -> None:
        self._categories: dict[str, int] = {}
        self._lock = threading.Lock()
        self._started = time.monotonic()

    def note_tool_started(self, tool_name: Any) -> None:
        category = classify_tool_name(tool_name)
        if not category:
            return
        with self._lock:
            if category not in self._categories and len(self._categories) >= _MAX_CATEGORIES:
                category = "other"
            self._categories[category] = self._categories.get(category, 0) + 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            categories = dict(self._categories)
        return {"categories": categories, "elapsed_seconds": max(0.0, time.monotonic() - self._started)}


def final_only_card_active(source: Any) -> bool:
    """True for a Feishu source when the per-deployment opt-in flag is set (default off)."""
    platform = str(getattr(getattr(source, "platform", None), "value", "") or "")
    return platform == Platform.FEISHU.value and env_var_enabled("FEISHU_FINAL_ONLY_CARD")


def final_only_card_recorder_allowed(disp: Any, source: Any) -> bool:
    """True for a final-only Feishu turn whose ORIGINAL resolved display permits tool progress.

    Must be read BEFORE ``quiet_display_for_final_only`` (which zeroes ``tool_progress_enabled"):
    tool_progress ``off``/``log`` modes, webhooks and bot-peer turns resolve it False, so those
    turns stay quiet and final-only but record no activity — the panel must never surface what
    the original settings never allowed to show. Duck-type tolerant for test doubles.
    """
    return final_only_card_active(source) and bool(getattr(disp, "tool_progress_enabled", False))


# Chat surfaces the final-only turn quiets. Off-only: nothing the user disabled gets turned
# back on, and approvals / clarify / notices / media lanes are separate paths, untouched.
_QUIET_DISPLAY_FIELDS: dict[str, Any] = {
    "tool_progress_enabled": False,
    "_thinking_enabled": False,
    "interim_assistant_messages_enabled": False,
    "needs_progress_queue": False,
    "_live_status_mode": "off",
    "_live_status_adapter": None,
}


def quiet_display_for_final_only(disp: Any, source: Any) -> Any:
    """Quiet the turn's chat display surfaces for a final-only Feishu turn (inert otherwise).

    Duck-type tolerant: test doubles may hand a plain namespace instead of the dataclass.
    """
    if not final_only_card_active(source):
        return disp
    if dataclasses.is_dataclass(disp) and not isinstance(disp, type):
        return dataclasses.replace(disp, **_QUIET_DISPLAY_FIELDS)
    for field, value in _QUIET_DISPLAY_FIELDS.items():
        setattr(disp, field, value)
    return disp


def stamp_final_card_activity(response: Any, turn_ctx: Any) -> None:
    """Stamp the safe per-turn activity snapshot onto the turn result (private key).

    ``_handle_message_with_agent`` moves it onto the event before the adapter delivers the
    final; a queued/interrupted chain naturally carries the terminal turn's stamp (the
    recursive inner run stamps its own result).
    """
    recorder = getattr(turn_ctx, "final_card_recorder", None)
    if recorder is None or not isinstance(response, dict):
        return
    response["_turn_final_activity"] = recorder.snapshot()


def attach_event_activity(event: Any, agent_result: Any) -> None:
    """Move the result's activity snapshot onto the event the final send will read.

    The snapshot only ever carries category counts and elapsed seconds; the adapter never
    receives (and cannot leak) raw tool data.
    """
    if not isinstance(agent_result, dict) or not hasattr(event, "source"):
        return
    activity = agent_result.pop("_turn_final_activity", None)
    if activity is not None:
        event._hermes_final_card_activity = activity
