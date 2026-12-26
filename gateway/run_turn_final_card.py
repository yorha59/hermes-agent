"""Feishu final-only card turn wiring (``FEISHU_FINAL_ONLY_CARD``, default off).

One quiet opt-in per Feishu *turn* (v3): while the agent works the chat shows exactly
ONE interactive card message — created early, updated in place while the turn runs,
and rewritten as the final answer (final markdown + default-collapsed 执行详情 panel)
when the turn ends. Every OTHER interim surface stays off (no tool-progress bubbles,
interim commentary, thinking, live status, long-running heartbeats or stream previews —
the quieting only ever turns surfaces OFF, so every existing disabled-progress /
visibility / safety gate stays in force). The live card is the only intermediate
surface: recorder-gated (no recorder — tool_progress off/log, webhook, bot peer,
scheduled heartbeat, muted diagnostic — means no live card and the v2 single final
send), driven by this module's ``TurnLiveCardController`` through duck-typed adapter
seams (the card JSON is built plugin-side; the gateway never imports the plugin), and
finalized by the adapter's final send (plugins/platforms/feishu/final_only_card.py).

The snapshot is category-level and name-level by construction: raw tool names, arguments,
outputs, commands, reasoning and interim prose are never recorded — only category counts,
labels mapped from tool names through a static table, and (v3.4) the single-line command/
operation details produced by the dedicated gate in run_turn_final_card_detail.py
(whitelisted tools only; redacted, blind-spot-masked, markdown-neutralized, bounded; text
that still looks credential-shaped is dropped entirely). Tool OUTPUTS are never read, so
nothing downstream can leak them. Per-turn isolation: the recorder and the live-card
controller live on the ``TurnContext``; no chat- or session-scoped state is shared between
turns.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import threading
import time
from contextlib import suppress
from typing import Any, Optional

from agent.async_utils import consume_detached_task_result, safe_schedule_threadsafe
from gateway.config import Platform
from utils import env_var_enabled

logger = logging.getLogger("gateway.run")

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

# Safe activity labels for the live card's 正在执行 section: the tool NAME ONLY, mapped through
# this static table to a Chinese verb phrase (exact names first, then prefixes). Raw names,
# arguments, previews and outputs are never read — the label is all that can ever leave.
_TOOL_LABEL_RULES: tuple[tuple[tuple[str, ...], tuple[str, ...], str], ...] = (
    (("terminal", "read_terminal", "close_terminal", "execute_code", "process_manage"), (), "执行命令"),
    (("web_search",), (), "搜索网页"),
    (("web_extract", "fetch"), (), "读取网页"),
    (("read_file",), (), "读取文件"),
    (("write_file", "edit_file"), (), "写入文件"),
    (("delegate_task",), (), "派发子任务"),
    ((), ("feishu", "lark"), "飞书操作"),
    ((), ("browser", "tab"), "操作浏览器"),
)
_FALLBACK_TOOL_LABEL = "其他操作"


def safe_tool_label(tool_name: Any) -> str:
    """The tool NAME's safe Chinese verb phrase ("" for names that are not tool activity)."""
    name = str(tool_name or "").strip().lower()
    if not name or name in _UNCOUNTED_TOOLS:
        return ""
    for exacts, _prefixes, label in _TOOL_LABEL_RULES:
        if name in exacts:
            return label
    for _exacts, prefixes, label in _TOOL_LABEL_RULES:
        if any(name.startswith(prefix) for prefix in prefixes):
            return label
    return _FALLBACK_TOOL_LABEL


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
    Besides the category counts it keeps a bounded "recent" list of safe labels and tracks
    every OPEN tool call as its own record (name + gated command detail): the live card's
    正在执行 section renders the running details — the real command, never the output —
    falling back to the name-level labels for tools whose arguments are not whitelisted.
    ``note_tool_finished`` pops the EARLIEST open call of that name (same-name calls can run
    in parallel), records its detail as ``last_detail`` (something to show between steps)
    and appends it to the bounded ``done_details`` the final card's collapsed panel lists.
    """

    # Recent-activity labels kept (newest last); the snapshot exposes the last 3.
    _RECENT_MAX = 5
    _RECENT_SNAPSHOT_MAX = 3
    _RUNNING_SNAPSHOT_MAX = 3
    # Command details: gate-capped at 160 chars; the recorder re-clips defensively.
    _RUNNING_DETAIL_SNAPSHOT_MAX = 3
    _DONE_DETAIL_MAX = 8
    _DETAIL_MAX_CHARS = 160

    __slots__ = ("_categories", "_done_details", "_last_detail", "_lock", "_recent", "_running",
                 "_seq", "_started")

    def __init__(self) -> None:
        self._categories: dict[str, int] = {}
        self._recent: list[str] = []
        self._running: list[tuple[int, str, str]] = []  # (seq, name, detail), insertion order
        self._lock = threading.Lock()
        self._started = time.monotonic()
        self._seq = 0
        self._last_detail = ""
        self._done_details: list[str] = []  # newest last, bounded by _DONE_DETAIL_MAX

    def note_tool_started(self, tool_name: Any, detail: str = "") -> None:
        """Tally a tool call. ``detail`` is the call's gated single-line command text ("" =
        this call's arguments are not displayable); it is stored per call so parallel
        same-name calls each carry their own command."""
        category = classify_tool_name(tool_name)
        label = safe_tool_label(tool_name)
        name = str(tool_name or "")
        with self._lock:
            if category:
                if category not in self._categories and len(self._categories) >= _MAX_CATEGORIES:
                    category = "other"
                self._categories[category] = self._categories.get(category, 0) + 1
            if label:
                self._seq += 1
                self._running.append((self._seq, name, str(detail or "")[: self._DETAIL_MAX_CHARS]))
                self._recent.append(label)
                del self._recent[:-self._RECENT_MAX]  # bounded, newest last

    def note_tool_finished(self, tool_name: Any) -> None:
        """A tool call returned (or failed): the EARLIEST open call of that name leaves the
        running set (FIFO — the agent fires lifecycle events in start order), and its detail
        becomes ``last_detail`` plus the newest ``done_details`` entry. A finish without a
        matching start is a no-op, never negative."""
        name = str(tool_name or "")
        with self._lock:
            index = next((i for i, (_seq, running_name, _detail) in enumerate(self._running)
                          if running_name == name), None)
            if index is None:
                return
            _seq, _name, detail = self._running.pop(index)
            if detail:
                self._last_detail = detail
                self._done_details.append(detail)
                del self._done_details[:-self._DONE_DETAIL_MAX]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            categories = dict(self._categories)
            recent = list(self._recent[-self._RECENT_SNAPSHOT_MAX:])
            seen, running = set(), []
            for _seq, name, _detail in self._running:
                label = safe_tool_label(name)
                if label and label not in seen:
                    seen.add(label)
                    running.append(label)
            detail_seen, running_details = set(), []
            for _seq, _name, detail in self._running:
                if detail and detail not in detail_seen:
                    detail_seen.add(detail)
                    running_details.append(detail[: self._DETAIL_MAX_CHARS])
            done_details = [item[: self._DETAIL_MAX_CHARS] for item in self._done_details]
        return {"categories": categories, "elapsed_seconds": max(0.0, time.monotonic() - self._started),
                "running": running[: self._RUNNING_SNAPSHOT_MAX], "recent": recent,
                "running_details": running_details[: self._RUNNING_DETAIL_SNAPSHOT_MAX],
                "last_detail": self._last_detail[: self._DETAIL_MAX_CHARS],
                "done_details": done_details}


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
    """Stamp the safe per-turn activity snapshot onto the turn result (private keys).

    The snapshot carries category counts, elapsed seconds and the gate-produced command
    details — never raw tool data.

    ``_handle_message_with_agent`` moves it onto the event before the adapter delivers the
    final; a queued/interrupted chain naturally carries the terminal turn's stamp (the
    recursive inner run stamps its own result). Also stops the turn's live-card updates
    (the turn has its result: no intermediate refresh may race the final) and stamps
    ``_turn_final_card_live_id`` so the adapter's final send rewrites the live card in
    place instead of minting a new message. A cardless turn (faster than the create
    debounce, failed create) stamps no id — the final is sent fresh (v2 shape).
    """
    recorder = getattr(turn_ctx, "final_card_recorder", None)
    if recorder is not None and isinstance(response, dict):
        response["_turn_final_activity"] = recorder.snapshot()
    live = getattr(turn_ctx, "final_card_live", None)
    if live is None:
        return
    live.stop()
    live_id = live.message_id
    if live_id and isinstance(response, dict):
        response["_turn_final_card_live_id"] = live_id


def attach_event_activity(event: Any, agent_result: Any) -> None:
    """Move the result's activity snapshot (and live-card id) onto the event the final
    send will read.

    The snapshot only ever carries category counts, elapsed seconds and the gated
    single-line command details (never raw tool data, never outputs); the adapter never
    receives (and cannot leak) anything else.
    """
    if not isinstance(agent_result, dict) or not hasattr(event, "source"):
        return
    activity = agent_result.pop("_turn_final_activity", None)
    if activity is not None:
        event._hermes_final_card_activity = activity
    live_id = agent_result.pop("_turn_final_card_live_id", None)
    if live_id:
        event._hermes_final_card_live_id = live_id


# The one-shot final-card attributes a delivery event carries (two written by
# ``attach_event_activity``, the completion flag by the plugin's final send).
_FINAL_CARD_EVENT_FIELDS = ('_hermes_final_card_activity', '_hermes_final_card_live_id',
                           '_hermes_final_card_final_done')


def clear_final_card_stamps(event: Any) -> None:
    """Drop the one-shot final-card attributes off a delivery event.

    A delivery event is single-use: a reused object must not swallow its next reply with a
    stale ``_hermes_final_card_final_done`` (the plugin's send short-circuits on it) or aim a
    later final at a retired live card with a stale id."""
    for name in _FINAL_CARD_EVENT_FIELDS:
        if hasattr(event, name):
            delattr(event, name)


# ── the live card (v3): ONE interactive card message per final-only turn ─────────────

# A turn shorter than this never mints an intermediate card (it would be created only to
# be immediately rewritten by the final); a longer turn gets its card this early.
_LIVE_CARD_CREATE_DELAY_S = 1.0
# Throttle: at most one in-place update per window, and never when the rendered content
# is unchanged (the fingerprint compares the quantized snapshot the card renders).
_LIVE_CARD_UPDATE_INTERVAL_S = 2.0
# Bound a dead card lane (message deleted, permission lost): stop refreshing — the final
# still attempts its single update of its own.
_LIVE_CARD_MAX_UPDATE_FAILURES = 3


class TurnLiveCardController:
    """Per-turn lifecycle of the ONE live Feishu card (agent-thread signals, loop sends).

    idle --(first signal, then the create debounce)--> live --(throttled in-place updates
    while the turn runs)--> the final delivery rewrites the same message (the adapter owns
    that step; this controller only hands it the message id). A failed create keeps the
    turn on the v2 single-final-send path; ``close()`` writes the terminal 已结束 state
    for a turn whose final the queued lane delivers (or discards) elsewhere. Every byte
    sent is the recorder's SAFE snapshot; the card JSON is built adapter-side.
    """

    __slots__ = (
        "_adapter", "_chat_id", "_clock", "_create_delay", "_hand_delivered", "_inflight",
        "_interval", "_last_fingerprint", "_last_update_ts", "_lock", "_message_id", "_metadata",
        "_recorder", "_reply_to", "_schedule", "_state", "_still_current", "_task",
        "_update_failures", "_updates", "_wakeup",
    )

    def __init__(
        self, *, adapter: Any, chat_id: str, reply_to: Optional[str], metadata: Any,
        recorder: Any, still_current: Any, schedule: Any,
        create_delay: float = _LIVE_CARD_CREATE_DELAY_S,
        interval: float = _LIVE_CARD_UPDATE_INTERVAL_S,
        clock: Any = time.monotonic,
    ) -> None:
        self._adapter = adapter
        self._chat_id = chat_id
        self._reply_to = reply_to
        self._metadata = metadata
        self._recorder = recorder
        self._still_current = still_current
        self._schedule = schedule
        self._create_delay = create_delay
        self._interval = interval
        self._clock = clock
        self._lock = threading.Lock()
        self._state = "idle"  # idle | live | dead | done (dead: no further updates)
        self._message_id: Optional[str] = None
        self._task: Optional[Any] = None
        self._wakeup: Optional[asyncio.Event] = None  # loop-owned
        self._inflight: Optional[asyncio.Future] = None  # the ONE request on the wire, shielded
        self._hand_delivered = False  # the card's final rewrite belongs to another lane
        self._last_fingerprint: Any = None
        self._last_update_ts: Optional[float] = None
        self._update_failures = 0
        self._updates = 0  # intermediate updates delivered (tests assert the throttle)

    # ── agent worker thread ──

    def note_progress(self) -> None:
        """A tool started (recorder tally) or the assistant produced its first token:
        make sure the card exists and shows the current snapshot. Never raises — the
        agent thread must not break on a presentation hop."""
        try:
            with self._lock:
                if self._state not in ("idle", "live"):
                    return
            self._schedule(self._kick())
        except Exception:
            logger.debug("live card signal failed", exc_info=True)

    # ── gateway loop ──

    @property
    def message_id(self) -> Optional[str]:
        """The live card's platform message id (None until created, forever if it never was)."""
        with self._lock:
            return self._message_id

    @property
    def intermediate_updates(self) -> int:
        """In-place intermediate updates delivered so far (throttled; tests/diagnostics)."""
        with self._lock:
            return self._updates

    async def _kick(self) -> None:
        if self._wakeup is None:
            self._wakeup = asyncio.Event()
        if self._task is None:
            self._task = asyncio.create_task(self._run())
        else:
            # Wake the throttle sleep NOW: without this the loop idles out its whole window on
            # every signal and a tool finishing mid-window never refreshes the running list.
            self._wakeup.set()

    async def _run(self) -> None:
        try:
            # Create debounce: a turn that finishes inside the window never mints a card.
            await asyncio.sleep(self._create_delay)
            with self._lock:
                if self._state != "idle":
                    return
            if not self._still_current():
                return
            if not await self._create():
                return
            while True:
                with self._lock:
                    if self._state != "live":
                        return
                try:
                    await asyncio.wait_for(self._wakeup.wait(), timeout=self._interval)
                except TimeoutError:
                    pass  # the periodic wake: the elapsed line ticks even without new tools
                self._wakeup.clear()
                with self._lock:
                    if self._state != "live":
                        return
                if not self._still_current():
                    return
                await self._refresh()
        except Exception:
            logger.debug("live card task failed", exc_info=True)

    async def _create(self) -> bool:
        """The ONE create. Any failure (rejected or ambiguous) keeps the turn on the v2
        single-final-send path — the answer is never at risk.

        The network await is SHIELDED and tracked as ``_inflight``: a stop() mid-request cancels
        only the loop, never the request already on the wire — the request task itself records
        the minted message id when it lands (even once the turn has ended), so the final rewrites
        THAT card instead of minting a second while the first stays 正在处理 forever."""
        snapshot = self._recorder.snapshot()
        self._inflight = asyncio.ensure_future(self._create_request(snapshot))
        result = await asyncio.shield(self._inflight)
        if result is None:
            with self._lock:
                if self._state == "idle":
                    self._state = "dead"
            return False
        # The create rendered this snapshot: the next refresh only fires when the rendered
        # content actually changes (the throttle window itself applies to updates only).
        self._last_fingerprint = self._fingerprint(snapshot)
        return True

    async def _create_request(self, snapshot: dict) -> Any:
        """The create request as its own task: runs to completion even when the refresh loop
        that awaited it was cancelled mid-shield (the HTTP is already out; the card will exist)."""
        try:
            result = await self._adapter.create_live_progress_card(
                chat_id=self._chat_id, reply_to=self._reply_to, metadata=self._metadata,
                activity=snapshot)
        except Exception as exc:  # health: allow BLE001 -- best-effort card create: any transport failure degrades to the v2 single-final path, never fails the turn
            logger.debug("live card create failed: %s", exc)
            return None
        message_id = str(getattr(result, "message_id", "") or "")
        if not (getattr(result, "success", False) and message_id):
            return None
        with self._lock:
            if self._state == "idle":
                self._state = "live"
            # Written even when the turn already ended (state "done"): the card exists on the
            # server and the final rewrite must find it — never a second card.
            self._message_id = message_id
        return result

    async def _refresh(self) -> None:
        """One throttled in-place update: skipped when the rendered content is unchanged
        or the throttle window since the last update has not elapsed. The network await is
        SHIELDED and tracked as ``_inflight`` so a stop() can cancel the loop but never the
        request on the wire — ``stop_and_wait`` bounds it instead."""
        snapshot = self._recorder.snapshot()
        fingerprint = self._fingerprint(snapshot)
        if fingerprint == self._last_fingerprint:
            return
        now = self._clock()
        if self._last_update_ts is not None and now - self._last_update_ts < self._interval:
            return
        self._inflight = asyncio.ensure_future(self._refresh_request(snapshot))
        result = await asyncio.shield(self._inflight)
        if getattr(result, "success", False):
            self._last_fingerprint = fingerprint
            self._last_update_ts = self._clock()
            self._update_failures = 0
            with self._lock:
                self._updates += 1
            return
        self._update_failures += 1
        if self._update_failures >= _LIVE_CARD_MAX_UPDATE_FAILURES:
            # A persistently failing lane (message deleted, permission lost): stop
            # refreshing — the final still attempts its single update of its own.
            with self._lock:
                self._state = "dead"

    async def _refresh_request(self, snapshot: dict) -> Any:
        """The refresh request as its own task (see ``_create_request``): completes even when
        the loop that awaited it was cancelled — a refresh that lands AFTER the final rewrite
        would overwrite the answer back to 正在处理, which ``stop_and_wait`` prevents by ordering."""
        try:
            return await self._adapter.update_live_progress_card(
                message_id=self.message_id, activity=snapshot)
        except Exception as exc:  # health: allow BLE001 -- best-effort card refresh: a transport failure stops refreshing, never fails the turn
            logger.debug("live card update failed: %s", exc)
            return None

    def stop(self) -> None:
        """No further intermediate updates: the turn has its result and the final delivery
        owns the card from here. Idempotent; safe from any thread. The ONE request already on
        the wire keeps running (shielded) — ``stop_and_wait`` is the bounded join for it."""
        with self._lock:
            if self._state == "done":
                return
            self._state = "done"
        self._cancel_task()

    async def stop_and_wait(self, timeout: float = 3.0) -> None:
        """``stop()`` the loop, then wait out the ONE request already on the wire (a create or
        refresh that was in flight when the turn ended): its HTTP cannot be cancelled, only
        bounded. A create finishing late still recorded its message id, so the final rewrites
        that card (no second card, no permanent 正在处理); a lagging refresh lands BEFORE the
        final rewrite, never after it (a late one would overwrite the answer back to mid-turn)."""
        self.stop()
        inflight = self._inflight
        if inflight is None:
            return
        try:
            await asyncio.wait_for(asyncio.shield(inflight), timeout)
        except (asyncio.CancelledError, TimeoutError, Exception):  # health: allow BLE001 S110 -- the join is best-effort by design: bounded (the turn ends even if the wire never answers), and a swallowed cancellation keeps the turn's own unwind intact
            pass

    def hand_delivered(self) -> None:
        """The card's final rewrite was handed to another delivery lane (the queued
        first-response send): the controller never writes it again — a ``close()`` now would
        overwrite the answer with 已结束."""
        with self._lock:
            self._hand_delivered = True
        self.stop()

    async def close(self) -> None:
        """Terminal state for a live card whose final is NOT delivered through the card
        (queued-lane plain send, interrupted turn): one best-effort 已结束 rewrite."""
        with self._lock:
            if self._hand_delivered:
                return
        self.stop()
        live_id = self.message_id
        if not live_id:
            return
        try:
            await self._adapter.update_live_progress_card(
                message_id=live_id, activity=self._recorder.snapshot(), closing=True)
        except Exception as exc:  # health: allow BLE001 -- best-effort card close: closing is already the fallback; a failure here has nothing left to degrade to
            logger.debug("live card close failed: %s", exc)

    def _cancel_task(self) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()

    @staticmethod
    def _fingerprint(snapshot: dict) -> Any:
        """What the card renders, quantized: category items, the running/recent safe labels,
        the running command details and last finished detail (a new command starting,
        finishing or changing refreshes the card as soon as the throttle window opens,
        never as an unchanged skip — the user wants to see the real command) and whole
        seconds of elapsed. ``done_details`` render only on the FINAL card, so they stay
        out of the live fingerprint."""
        def _labels(key):
            value = snapshot.get(key) if isinstance(snapshot, dict) else None
            return tuple(str(item) for item in value) if isinstance(value, list) else ()
        categories = snapshot.get("categories") if isinstance(snapshot, dict) else None
        items = tuple(sorted((str(k), int(v)) for k, v in categories.items())) \
            if isinstance(categories, dict) else ()
        elapsed = int(float(snapshot.get("elapsed_seconds") or 0.0)) \
            if isinstance(snapshot, dict) else 0
        return (items, _labels("running"), _labels("recent"), _labels("running_details"),
                str(snapshot.get("last_detail") or "") if isinstance(snapshot, dict) else "", elapsed)


def open_final_card_live(adapter: Any, turn_ctx: Any) -> Any:
    """The turn's live-card controller, or ``None`` when the adapter cannot host one.

    Duck-typed on the adapter's live-card seams so non-Feishu adapters (and test
    doubles) stay inert — the gateway never imports the plugin's card layout. The
    cadence constants are read at call time so tests can tighten them via monkeypatch.
    """
    if adapter is None or not (
        callable(getattr(adapter, "create_live_progress_card", None))
        and callable(getattr(adapter, "update_live_progress_card", None))
    ):
        return None
    loop = getattr(turn_ctx, "_loop_for_step", None)

    def _hop(coro: Any) -> None:
        fut = safe_schedule_threadsafe(coro, loop, logger=logger, log_message="live card hop failed")
        if fut is not None:
            fut.add_done_callback(consume_detached_task_result)

    return TurnLiveCardController(
        adapter=adapter, chat_id=turn_ctx.source.chat_id, reply_to=turn_ctx.event_message_id,
        metadata=turn_ctx._status_thread_metadata, recorder=turn_ctx.final_card_recorder,
        still_current=turn_ctx._run_still_current, schedule=_hop,
        create_delay=_LIVE_CARD_CREATE_DELAY_S, interval=_LIVE_CARD_UPDATE_INTERVAL_S,
    )


async def close_final_card_live(turn_ctx: Any) -> None:
    """Close the turn's live card on the queued/interrupted handoff (its final is
    delivered — or discarded — outside the card lane, so the card must not keep
    claiming 正在处理). Best-effort: never blocks the follow-up turn."""
    live = getattr(turn_ctx, "final_card_live", None)
    if live is None:
        return
    with suppress(Exception):
        await live.close()
