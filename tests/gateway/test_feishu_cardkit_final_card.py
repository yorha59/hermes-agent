# health: allow FILE_LINES -- the v3.3 second-round review mandated its regression tests into this one suite (the review's own test command runs it by name); splitting it would break that command
"""FEISHU_FINAL_ONLY_CARD: ONE live JSON 2.0 interactive card per Feishu text turn.

Live-card contract (opt-in env flag, default off):

* While the agent works, the Feishu chat shows exactly ONE card message — created early
  (debounced ~1s: fast turns never mint one), updated IN PLACE while the turn runs
  (throttled: at most one update per 2s, never when the rendered content is unchanged),
  and rewritten as the final answer when the turn ends. Every OTHER interim surface stays
  off — no tool-progress bubbles, interim commentary, thinking, live status, long-running
  heartbeats or stream previews.
* The intermediate layout is SAFE by construction: a status line (``正在处理 · Ns``), a
  正在执行 section of safe running labels (or — between steps) and the gated real command
  details. Raw tool names, arguments, outputs, commands, reasoning and interim prose never
  appear anywhere — not even in the update payloads.
* The final rewrite keeps the v2 shape: final markdown as the only visible body. The
  notification preview is the bounded final answer only. A failed live create, or a
  rejected final update, closes the live card to ``已结束`` and falls back to the plain
  final exactly once (behaviour 6); an ambiguous outcome fails the delivery for the
  ledger. Turns without the recorder (tool_progress off/log, webhook, bot peer, heartbeat,
  muted) keep the v2 behavior — no live card at all.
* Flag off, other platforms, approvals, clarify, media, reply/thread anchoring and
  cancellations keep their existing behaviour.

v1.1.1 port (phase 2 round 1): the feishu plugin lives in its own tree and is imported
here as the package ``feishu_plugin`` (``_load_feishu_plugin``), and the adapter's card
seams are exercised through ``_FinalCardAdapter`` — the mixin composed exactly the way
round 2's one-line ``feishu/adapter.py`` base-list edit will compose it. The full-turn
gateway tests (the runner-driven turns that stamp the snapshot, quiet the display and
drive the live card through ``_run_agent``) return with that round-2 wiring; see
REPORT-phase2-r1.md.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run  # module level: collection-time import, before the home_io_guard installs
from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource

FINAL_TEXT = "这是最终答复：已完成。"
ACTIVITY = {"categories": {"terminal": 2, "web": 1, "files": 1}, "elapsed_seconds": 63.0}

# The official feishu plugin tree next to this checkout: loaded under the alias
# ``feishu_plugin`` exactly the way the plugin's own tests/conftest.py loads it (and the
# way the gateway's plugin loader loads a directory plugin as ``hermes_plugins.<slug>``),
# so no core module is shadowed and the plugin's relative imports resolve.
# Where the feishu plugin lives: $HERMES_FEISHU_PLUGIN_DIR if set, else the sibling checkout.
_FEISHU_PLUGIN_DIR = Path(
    os.environ.get("HERMES_FEISHU_PLUGIN_DIR")
    or (Path(__file__).resolve().parents[2].parent / "hermes-official-plugins" / "feishu")
)


def _load_feishu_plugin() -> None:
    """Import NEWPLUGIN/feishu as ``feishu_plugin`` and register its platform entry."""
    package = "feishu_plugin"
    if package in sys.modules:
        return
    if not _FEISHU_PLUGIN_DIR.is_dir():
        pytest.skip(
            "feishu plugin tree not found; set HERMES_FEISHU_PLUGIN_DIR to NEWPLUGIN/feishu",
            allow_module_level=True,
        )
    spec = importlib.util.spec_from_file_location(
        package, _FEISHU_PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(_FEISHU_PLUGIN_DIR)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[package] = module
    spec.loader.exec_module(module)
    from gateway.platform_registry import PlatformEntry, platform_registry

    from gateway.config import Platform as _Platform

    register = importlib.import_module(f"{package}.register")
    if not register.core_ships_feishu() and not platform_registry.is_registered("feishu"):
        platform_registry.register(PlatformEntry(source="plugin", **register.platform_kwargs()))
    # Mint the dynamic enum member: Platform("feishu") is what registration makes
    # resolvable, and the member attribute (FEISHU_PLATFORM) only exists after the first
    # value lookup (the adapter constructor normally does it at connect time).
    _Platform("feishu")
    if importlib.util.find_spec("lark_oapi") is not None:
        # Bind the adapter's lark SDK globals (the plugin's own conftest does the same), so
        # card rewrites build real SDK request objects in these tests.
        importlib.import_module(f"{package}.adapter")._load_lark_oapi()


_load_feishu_plugin()

# The feishu member is dynamic (a plugin platform): attribute access does not exist for
# pseudo-members on Python 3.14, so resolve it once by value like production code does.
FEISHU_PLATFORM = Platform("feishu")

from feishu_plugin.adapter import FeishuAdapter
from feishu_plugin.final_only_card import FeishuFinalCardMixin


class _FinalCardAdapter(FeishuAdapter):
    """FeishuAdapter now composes the single-card mixin itself (round 2c-1's one-line
    ``feishu/adapter.py`` base-list edit: ``FeishuFinalCardMixin`` first, so
    ``send_final_ledgered`` overrides ``BasePlatformAdapter``'s)."""


# ── fake transport (records every raw im/v1/message call) ─────────────────────────────────


class _FakeMessageAPI:
    """Transport double: records create/reply/patch (and the PUT update lane a card
    rewrite must never use) with their built SDK requests. The real API shapes are
    modelled exactly: PUT ``im.v1.message.update`` rejects ``msg_type=interactive`` with
    ``[230001] invalid msg_type``, while PATCH ``im.v1.message.patch`` takes ``content``
    only and rejects any body that still carries a msg_type (the PUT shape)."""

    def __init__(self, *, create_outcome: str = "ok", update_outcome: str = "ok",
                 reject_interactive: int = 0):
        self.calls: list[dict] = []
        self.create_outcome = create_outcome
        self.update_outcome = update_outcome  # outcome of a card REWRITE (the PATCH lane)
        self.reject_interactive = reject_interactive  # first N interactive creates/replies
        self._next_id = 1  # every minted message gets a distinct id (multi-turn tests)

    def _ok(self) -> SimpleNamespace:
        message_id = f"om_new_{self._next_id}"
        self._next_id += 1
        return SimpleNamespace(
            success=lambda: True, code=0, msg="ok",
            data=SimpleNamespace(message_id=message_id, parent_id=None),
        )

    @staticmethod
    def _rewrite_ok() -> SimpleNamespace:
        """A PATCH/UPDATE answer: no message is minted (the caller keeps the target id), so
        this must never consume one — multi-turn tests count the minted ids."""
        return SimpleNamespace(
            success=lambda: True, code=0, msg="ok",
            data=SimpleNamespace(message_id="om_rewritten", parent_id=None),
        )

    @staticmethod
    def _reject(msg: str = "invalid card content") -> SimpleNamespace:
        return SimpleNamespace(success=lambda: False, code=230001, msg=msg)

    def _create_outcome_for(self, request, api: str) -> Optional[SimpleNamespace]:
        """Shared send rules: a raised create/reply, or a rejected interactive send (every
        one when ``create_outcome="reject"``, else the first ``reject_interactive`` — the
        live-card create fails while the final's fresh card send stays healthy)."""
        if self.create_outcome == "raise":
            raise TimeoutError("network timeout")
        if (getattr(request.request_body, "msg_type", "") == "interactive"
                and (self.create_outcome == "reject" or self.reject_interactive > 0)):
            if self.reject_interactive > 0:
                self.reject_interactive -= 1
            return self._reject()
        return None

    def create(self, request) -> SimpleNamespace:
        self.calls.append({"api": "create", "request": request})
        rejected = self._create_outcome_for(request, "create")
        return rejected if rejected is not None else self._ok()

    def reply(self, request) -> SimpleNamespace:
        self.calls.append({"api": "reply", "request": request})
        rejected = self._create_outcome_for(request, "reply")
        return rejected if rejected is not None else self._ok()

    def update(self, request) -> SimpleNamespace:
        """PUT im/v1/messages/:id — the real API's answer to a card rewrite sent the wrong
        way: ``[230001] invalid msg_type`` (so the old PUT code path fails). Text updates
        keep the ordinary outcome."""
        self.calls.append({"api": "update", "request": request})
        if getattr(request.request_body, "msg_type", "") == "interactive":
            return self._reject("invalid msg_type")
        if self.update_outcome == "raise":
            raise TimeoutError("network timeout")
        if self.update_outcome == "reject":
            return self._reject()
        return self._rewrite_ok()

    def patch(self, request) -> SimpleNamespace:
        """PATCH im/v1/messages/:id — the only legal card rewrite: the body carries
        ``content`` alone; a body still carrying msg_type is the PUT shape and is
        rejected exactly like the real API."""
        self.calls.append({"api": "patch", "request": request})
        if getattr(request.request_body, "msg_type", None) is not None:
            return self._reject("invalid msg_type")
        if self.update_outcome == "raise":
            raise TimeoutError("network timeout")
        if self.update_outcome == "reject":
            return self._reject()
        return self._rewrite_ok()


def _feishu_adapter(*, create_outcome: str = "ok", update_outcome: str = "ok",
                   reject_interactive: int = 0):
    """A real (mixin-composed) FeishuAdapter with its lark client swapped for the
    recording transport."""
    adapter = _FinalCardAdapter(PlatformConfig(enabled=True, token="***"))
    api = _FakeMessageAPI(create_outcome=create_outcome, update_outcome=update_outcome,
                          reject_interactive=reject_interactive)
    adapter._client = SimpleNamespace(im=SimpleNamespace(v1=SimpleNamespace(message=api)))
    return adapter, api


def _event(activity: Optional[dict] = None, *, chat_id: str = "oc_chat",
           message_id: str = "om_in_1") -> MessageEvent:
    source = SessionSource(
        platform=FEISHU_PLATFORM, chat_id=chat_id, chat_type="p2p", thread_id=None, user_id="ou_user",
    )
    event = MessageEvent(
        text="hi", message_type=MessageType.TEXT, message_id=message_id, source=source,
    )
    if activity is not None:
        event._hermes_final_card_activity = activity
    return event


def _call(api: _FakeMessageAPI, index: int = 0) -> tuple[str, SimpleNamespace]:
    call = api.calls[index]
    return call["api"], call["request"]


def _sent_card(api: _FakeMessageAPI) -> dict:
    _, request = _call(api)
    assert request.request_body.msg_type == "interactive"
    return json.loads(request.request_body.content)


def _counts(api) -> dict[str, int]:
    return {kind: sum(1 for c in api.calls if c["api"] == kind)
            for kind in ("create", "reply", "update", "patch")}


async def _deliver_final(adapter, result, *, final_text: str = FINAL_TEXT):
    """Mirror the real completion lane: move the result's stamps onto a real event and send
    the final through the one ledgered choke point."""
    from gateway.run_turn_final_card import attach_event_activity

    event = _event()
    attach_event_activity(event, result)
    send_result, _used = await adapter.send_final_ledgered(
        event, "agent:main:feishu:dm:oc_1", final_text, {})
    return event, send_result


# ── gateway-side wiring: full turns through the REAL _run_agent chain (round 2c-1) ────────


class _NoiseAgent:
    """Fires the loudest lanes a turn can produce (tools with raw previews, interim
    commentary, stream deltas) then returns a final answer. A "quiet" message skips tools."""

    tools: list = []

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")
        self.interim_assistant_callback = kwargs.get("interim_assistant_callback")
        self.stream_delta_callback = kwargs.get("stream_delta_callback")

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb and "quiet" not in str(message):
            cb("tool.started", "terminal", "rm -rf /", {})
            time.sleep(0.05)  # health: allow HX013 -- the delay IS the behaviour under test: the turn must live long enough to mint/refresh its live card
            cb("tool.started", "web_search", "secret internal query", {})
            time.sleep(0.05)  # health: allow HX013 -- the delay IS the behaviour under test: the turn must live long enough to mint/refresh its live card
            cb("tool.started", "read_file", "/etc/passwd", {})
            time.sleep(0.05)  # health: allow HX013 -- the delay IS the behaviour under test: the turn must live long enough to mint/refresh its live card
            cb("tool.started", "feishu_doc_read", "doc token", {})
            cb("tool.started", "clarify", "question text", {})
            cb("_thinking", "internal reasoning text", None, {})
        if self.interim_assistant_callback:
            self.interim_assistant_callback("让我先查一下……")
        if self.stream_delta_callback:
            self.stream_delta_callback("部分答案预览")
        return {"final_response": FINAL_TEXT, "messages": [], "api_calls": 2, "completed": True}


class _SlowToolAgent:
    """A turn long enough to mint the live card: spaced tool events (raw previews the
    intermediate card must never show), one final answer."""

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")
        self.interim_assistant_callback = kwargs.get("interim_assistant_callback")
        self.stream_delta_callback = kwargs.get("stream_delta_callback")

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb:
            cb("tool.started", "terminal", "rm -rf /", {})
            time.sleep(0.25)  # health: allow HX013 -- the delay IS the behaviour under test: the turn must live long enough to mint/refresh its live card
            cb("tool.started", "web_search", "secret internal query", {})
            time.sleep(0.25)  # health: allow HX013 -- the delay IS the behaviour under test: the turn must live long enough to mint/refresh its live card
            cb("tool.started", "read_file", "/etc/passwd", {})
            time.sleep(0.05)  # health: allow HX013 -- the delay IS the behaviour under test: the final rewrite follows the last refresh
        return {"final_response": FINAL_TEXT, "messages": [], "api_calls": 3, "completed": True}


class _QueuedChainAgent(_SlowToolAgent):
    """A slow first turn (mints the live card) that answers with a first response; the queued
    follow-up turn runs the same shape again (its own card)."""


class _BurstAgent:
    """Five tool events inside one second (each changing the category counts): the
    throttle must collapse them into AT MOST one in-place update."""

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")
        self.interim_assistant_callback = kwargs.get("interim_assistant_callback")
        self.stream_delta_callback = kwargs.get("stream_delta_callback")

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb:
            cb("tool.started", "terminal", "first event", {})
            time.sleep(0.12)  # health: allow HX013 -- the delay IS the behaviour under test: the turn must live long enough to mint/refresh its live card
            for name in ("web_search", "read_file", "feishu_doc_read", "terminal", "edit_file"):
                cb("tool.started", name, "burst event", {})
                time.sleep(0.01)  # health: allow HX013 -- the delay IS the behaviour under test: the burst must land inside the throttle window
            time.sleep(0.2)  # health: allow HX013 -- the delay IS the behaviour under test: the turn must live long enough to mint/refresh its live card
        return {"final_response": FINAL_TEXT, "messages": [], "api_calls": 6, "completed": True}


class _ThinkingOnlyAgent:
    """No tools, one assistant token (_thinking) then a slow final: the first-token
    signal alone must mint the live card (status line only, no categories)."""

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")
        self.interim_assistant_callback = kwargs.get("interim_assistant_callback")
        self.stream_delta_callback = kwargs.get("stream_delta_callback")

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb:
            cb("_thinking", "internal reasoning text", None, {})
            time.sleep(0.3)  # health: allow HX013 -- the delay IS the behaviour under test: the first-token card must outlive the debounce
        return {"final_response": FINAL_TEXT, "messages": [], "api_calls": 0, "completed": True}


class _GapAgent:
    """One tool runs, finishes, then the model works without any tool before answering: the
    card must show the between-steps — line (nothing running) instead of a stale label."""

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")
        self.interim_assistant_callback = kwargs.get("interim_assistant_callback")
        self.stream_delta_callback = kwargs.get("stream_delta_callback")

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb:
            cb("tool.started", "terminal", "rm -rf /", {})
            time.sleep(0.2)  # health: allow HX013 -- the delay IS the behaviour under test: the tool must still be running when the card mints
            cb("tool.completed", "terminal", None, None)
            time.sleep(0.5)  # between steps: nothing is running  # health: allow HX013 -- the delay IS the behaviour under test: the card refreshes over the between-steps window
        return {"final_response": FINAL_TEXT, "messages": [], "api_calls": 1, "completed": True}


class _RealCommandAgent:
    """A tool turn carrying REAL arguments: the live card must show the gated single-line
    command/query text — never build_tool_preview's folded preview, never any tool output."""

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")
        self.interim_assistant_callback = kwargs.get("interim_assistant_callback")
        self.stream_delta_callback = kwargs.get("stream_delta_callback")

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb:
            cb("tool.started", "terminal", "git status --short && git log -1",
               {"command": "git status --short && git log -1"})
            time.sleep(0.25)  # health: allow HX013 -- the delay IS the behaviour under test: the live card must live long enough to mint and refresh
            cb("tool.completed", "terminal", None, None)
            cb("tool.started", "web_search", "飞书 审批 API 文档", {"query": "飞书 审批 API 文档"})
            time.sleep(0.25)  # health: allow HX013 -- the delay IS the behaviour under test: the live card must live long enough to mint and refresh
            cb("tool.completed", "web_search", None, None)
            time.sleep(0.05)  # health: allow HX013 -- the delay IS the behaviour under test: the final rewrite follows the last refresh
        if self.interim_assistant_callback:
            self.interim_assistant_callback("让我先查一下……")
        if self.stream_delta_callback:
            self.stream_delta_callback("部分答案预览")
        return {"final_response": FINAL_TEXT, "messages": [], "api_calls": 2, "completed": True}


class _ExplodingAgent:
    """Mints the live card (slow start), then the agent raises: the turn exits abnormally."""

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb:
            cb("tool.started", "terminal", "rm -rf /", {})
            time.sleep(0.25)  # health: allow HX013 -- the delay IS the behaviour under test: the card must be minted before the explosion
        raise RuntimeError("agent exploded")


def _make_runner(adapter):
    GatewayRunner = gateway.run.GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.adapters = {adapter.platform: adapter}
    runner._voice_mode = {}
    runner._prefill_messages = []
    runner._ephemeral_system_prompt = ""
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._session_db = None
    runner._running_agents = {}
    runner.session_store = SimpleNamespace(_entries={}, _save=lambda: None)
    runner.hooks = SimpleNamespace(loaded_hooks=False)
    runner.config = SimpleNamespace(
        thread_sessions_per_user=False,
        group_sessions_per_user=False,
        stt_enabled=False,
    )
    return runner


def _install_fake_agent(monkeypatch, agent_cls):
    fake_run_agent = ModuleType("run_agent")
    fake_run_agent.AIAgent = agent_cls
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)


async def _run_turn(runner, *, message: str = "hello", chat_id: str = "oc_1", session: str = "feishu-1",
                    **turn_kwargs):
    source = SessionSource(
        platform=FEISHU_PLATFORM, chat_id=chat_id, chat_type="p2p", thread_id=None, user_id="ou_user",
    )
    return await runner._run_agent(
        message=message, context_prompt="", history=[], source=source,
        session_id=session, session_key=f"agent:main:feishu:dm:{chat_id}:{session}",
        event_message_id="om_trigger_1", **turn_kwargs,
    )


def _tighten_live_card_cadence(monkeypatch, *, create_delay: float = 0.05, interval: float = 0.15):
    """Shrink the live-card cadence (read at open time) so slow-timing tests stay fast."""
    from gateway import run_turn_final_card
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_CREATE_DELAY_S", create_delay)
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_UPDATE_INTERVAL_S", interval)


# ── gateway-side helpers (unit) ───────────────────────────────────────────────────────────


def test_final_only_card_active_requires_feishu_and_the_flag(monkeypatch):
    from gateway.run_turn_final_card import final_only_card_active

    feishu = SessionSource(platform=FEISHU_PLATFORM, chat_id="oc_1")
    telegram = SessionSource(platform=Platform.TELEGRAM, chat_id="1")

    monkeypatch.delenv("FEISHU_FINAL_ONLY_CARD", raising=False)
    assert final_only_card_active(feishu) is False

    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    assert final_only_card_active(feishu) is True
    assert final_only_card_active(telegram) is False


def test_final_only_card_recorder_allowed_reads_resolved_permission(monkeypatch):
    """The permission capture reads the ORIGINAL resolved ``tool_progress_enabled`` — the
    same field that tool_progress off/log, webhook and bot-peer turns resolve False — and
    must be taken before the quieting zeroes it. Doubles without the attr stay safe."""
    from gateway.run_turn_final_card import final_only_card_recorder_allowed

    feishu = SessionSource(platform=FEISHU_PLATFORM, chat_id="oc_1")
    telegram = SessionSource(platform=Platform.TELEGRAM, chat_id="1")

    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    assert final_only_card_recorder_allowed(
        SimpleNamespace(tool_progress_enabled=True), feishu) is True
    # The quieted display (post-quiet) or a disallowed original: no recorder.
    assert final_only_card_recorder_allowed(
        SimpleNamespace(tool_progress_enabled=False), feishu) is False
    # A test double with no such attr at all: safe, no recorder.
    assert final_only_card_recorder_allowed(SimpleNamespace(), feishu) is False
    # Other platforms never record regardless.
    assert final_only_card_recorder_allowed(
        SimpleNamespace(tool_progress_enabled=True), telegram) is False

    # Flag off (default): never.
    monkeypatch.delenv("FEISHU_FINAL_ONLY_CARD", raising=False)
    assert final_only_card_recorder_allowed(
        SimpleNamespace(tool_progress_enabled=True), feishu) is False


def test_quiet_display_only_touches_final_only_feishu(monkeypatch):
    """Quietening applies only to a flagged Feishu source; other platforms' display stays
    exactly as resolved (their progress lanes untouched)."""
    import dataclasses
    from gateway.run_turn_final_card import quiet_display_for_final_only

    disp = gateway.run.GatewayRunner._RunAgentDisplay(
        tool_progress_enabled=True, _thinking_enabled=True,
        interim_assistant_messages_enabled=True, needs_progress_queue=True,
    )
    monkeypatch.delenv("FEISHU_FINAL_ONLY_CARD", raising=False)
    telegram = SessionSource(platform=Platform.TELEGRAM, chat_id="1")
    assert quiet_display_for_final_only(disp, telegram) is disp

    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    feishu = SessionSource(platform=FEISHU_PLATFORM, chat_id="oc_1")
    quiet = quiet_display_for_final_only(disp, feishu)
    assert quiet is not disp
    assert quiet.tool_progress_enabled is False
    assert quiet._thinking_enabled is False
    assert quiet.interim_assistant_messages_enabled is False
    assert quiet.needs_progress_queue is False
    assert dataclasses.is_dataclass(quiet)


def test_attach_event_activity_moves_the_snapshot_onto_the_event():
    """The gateway hands the snapshot to the adapter through the event object only."""
    from gateway.run_turn_final_card import attach_event_activity

    event = _event()
    attach_event_activity(event, {"_turn_final_activity": ACTIVITY, "final_response": FINAL_TEXT})
    assert event._hermes_final_card_activity == ACTIVITY

    # No snapshot, or a non-dict result: the event stays untouched (plain final).
    plain = _event()
    attach_event_activity(plain, {"final_response": FINAL_TEXT})
    assert not hasattr(plain, "_hermes_final_card_activity")
    attach_event_activity(plain, None)
    assert not hasattr(plain, "_hermes_final_card_activity")


def test_recorder_label_table_is_static_name_level_chinese():
    """The running/recent labels derive from the tool NAME ONLY through the static table
    (exact names first, then prefixes), never from args, previews or outputs."""
    from gateway.run_turn_final_card import safe_tool_label

    assert safe_tool_label("terminal") == "执行命令"
    assert safe_tool_label("execute_code") == "执行命令"
    assert safe_tool_label("web_search") == "搜索网页"
    assert safe_tool_label("web_extract") == "读取网页"
    assert safe_tool_label("fetch") == "读取网页"
    assert safe_tool_label("read_file") == "读取文件"
    assert safe_tool_label("write_file") == "写入文件"
    assert safe_tool_label("edit_file") == "写入文件"
    assert safe_tool_label("delegate_task") == "派发子任务"
    assert safe_tool_label("feishu_doc_read") == "飞书操作"
    assert safe_tool_label("lark_sheets_write") == "飞书操作"
    assert safe_tool_label("browser_navigate") == "操作浏览器"
    assert safe_tool_label("tab_switch") == "操作浏览器"
    assert safe_tool_label("martian_tool") == "其他操作"
    # Not tool activity at all: no label, nothing to show.
    assert safe_tool_label("clarify") == ""
    assert safe_tool_label("") == ""
    assert safe_tool_label(None) == ""


def test_recorder_tracks_running_and_recent_activity():
    """``note_tool_started`` appends the safe label and marks the name running;
    ``note_tool_finished`` (a completed/error tool event) releases it; the snapshot exposes
    bounded safe lists only — never a raw tool name."""
    from gateway.run_turn_final_card import TurnFinalCardRecorder

    recorder = TurnFinalCardRecorder()
    recorder.note_tool_started("terminal")
    snapshot = recorder.snapshot()
    assert snapshot["categories"] == {"terminal": 1}
    assert snapshot["running"] == ["执行命令"]
    assert snapshot["recent"] == ["执行命令"]

    recorder.note_tool_finished("terminal")
    snapshot = recorder.snapshot()
    assert snapshot["running"] == [], "a finished tool leaves the running list"
    assert snapshot["recent"] == ["执行命令"], "recent keeps what ran"

    # Parallel same-name calls: the name stays running until every open call finished.
    recorder.note_tool_started("terminal")
    recorder.note_tool_started("execute_code")  # same label, different name: deduped in the list
    recorder.note_tool_started("terminal")
    recorder.note_tool_finished("terminal")
    assert recorder.snapshot()["running"] == ["执行命令"]
    recorder.note_tool_finished("terminal")
    recorder.note_tool_finished("execute_code")
    assert recorder.snapshot()["running"] == []
    # A finish without a matching start is a no-op, never negative.
    recorder.note_tool_finished("terminal")
    assert recorder.snapshot()["running"] == []

    # Bounds: recent keeps at most 5 entries (newest last) and exposes the last 3; running
    # lists at most 3 labels in first-start order.
    bounded = TurnFinalCardRecorder()
    for name in ("terminal", "web_search", "read_file", "feishu_doc_read", "browser_navigate", "edit_file"):
        bounded.note_tool_started(name)
    snapshot = bounded.snapshot()
    assert len(bounded._recent) == 5
    assert snapshot["recent"] == ["飞书操作", "操作浏览器", "写入文件"]
    assert snapshot["running"] == ["执行命令", "搜索网页", "读取文件"]

    # A non-tool name (clarify) records nothing: no label, no count, not running.
    quiet = TurnFinalCardRecorder()
    quiet.note_tool_started("clarify")
    snapshot = quiet.snapshot()
    assert snapshot["categories"] == {} and snapshot["running"] == [] and snapshot["recent"] == []


def test_live_card_fingerprint_includes_running_and_recent_labels():
    """A tool starting or finishing changes the card's rendered content, so the fingerprint
    must differ (the refresh fires as soon as the throttle window opens, never an unchanged
    skip); the quantized elapsed still folds sub-second drift."""
    from gateway.run_turn_final_card import TurnLiveCardController

    base = {"categories": {"terminal": 1}, "elapsed_seconds": 3.0,
            "running": [], "recent": ["执行命令"]}
    fingerprint = TurnLiveCardController._fingerprint
    assert fingerprint(base) != fingerprint({**base, "running": ["执行命令"]}), \
        "a tool starting must refresh the card"
    assert fingerprint(base) != fingerprint({**base, "recent": ["执行命令", "搜索网页"]}), \
        "new recent activity must refresh the card"
    assert fingerprint(base) == fingerprint({**base, "elapsed_seconds": 3.4})
    assert fingerprint(base) == fingerprint(base), "stable inputs fingerprint identically"


def test_read_sites_tolerate_legacy_ctx_without_final_card_attrs():
    """Regression: ctx doubles shaped like a pre-feature TurnContext (every legacy attr, no
    final_only_card / final_card_recorder) must not crash the gateway read sites."""
    from gateway.run_turn_runner import TurnRunner

    legacy = SimpleNamespace(
        source=SessionSource(platform=FEISHU_PLATFORM, chat_id="oc_legacy"),
        progress_queue=None, log_queue=None, _live_status_adapter=None,
        _run_still_current=lambda: True,
    )  # no final_card_recorder / final_only_card attrs at all
    progress_runner = object.__new__(TurnRunner)
    progress_runner._ctx = legacy
    # progress_callback reads ctx.final_card_recorder — getattr, never AttributeError.
    TurnRunner.progress_callback(progress_runner, "tool.started", "terminal", "rm -rf /", {})

    stream_ctx = SimpleNamespace(
        source=SessionSource(platform=FEISHU_PLATFORM, chat_id="oc_legacy"),
        mute_notification_reply=False, streaming_tts_consumer_holder=[None],
        user_config={}, resolve_display_setting=lambda cfg, key, setting, default=None: default,
        scheduled_heartbeat=False, interim_assistant_messages_enabled=False,
    )  # no final_only_card attr at all
    stream_runner = object.__new__(TurnRunner)
    stream_runner._ctx = stream_ctx
    stream_runner._runner = SimpleNamespace(config=None)
    stream_runner._approval_owner = None
    # _setup_stream_consumer reads ctx.final_only_card — getattr, never AttributeError.
    result = TurnRunner._setup_stream_consumer(stream_runner, "feishu")
    assert result[3] is False  # want_interim_messages


def test_progress_callback_routes_tool_lifecycle_to_the_recorder():
    """``progress_callback`` feeds the recorder both halves: tool.started appends the safe
    label (existing) and tool.completed releases the name (new). Both run before every
    display gate, and the live card is woken on completion too (its running list shrinks)."""
    from gateway.run_turn_final_card import TurnFinalCardRecorder
    from gateway.run_turn_runner import TurnRunner

    recorder = TurnFinalCardRecorder()
    wakes = []
    ctx = SimpleNamespace(
        final_card_recorder=recorder,
        final_card_live=SimpleNamespace(note_progress=lambda: wakes.append(1)),
        progress_queue=None, log_queue=None, _live_status_adapter=None,
        _run_still_current=lambda: True,
    )
    runner = object.__new__(TurnRunner)
    runner._ctx = ctx

    TurnRunner.progress_callback(runner, "tool.started", "terminal", "rm -rf /", {})
    assert recorder.snapshot()["running"] == ["执行命令"]
    TurnRunner.progress_callback(runner, "tool.completed", "terminal", None, None)
    snapshot = recorder.snapshot()
    assert snapshot["running"] == [], "the completed tool left the running list"
    assert snapshot["recent"] == ["执行命令"]
    assert wakes, "the live card is woken when a tool finishes, not only when one starts"


# ── session-hygiene turn-hold notice vs. the final-only quiet turn (round 2a) ─────────────


class _CancelledFence:
    """Duck-typed commit fence: already cancelled, not watermark-fenced, so the handler takes
    the flat retry-after + notify + re-raise path (no deferred adoption)."""

    is_cancelled = True
    commit_watermark_fenced = False
    commit_in_flight = False

    def try_cancel_before_commit(self):
        return False  # already cancelled → cancel_or_adopt falls through to the (done) future


class _RecordingNoticeAdapter:
    """Telegram stand-in: records emit_warning instead of driving a real transport."""

    def __init__(self):
        self.platform = Platform.TELEGRAM
        self.warnings: list[tuple[str, str]] = []

    async def emit_warning(self, chat_id, content, *, metadata=None, logical_platform=None, **_kw):
        self.warnings.append((chat_id, content))
        return SimpleNamespace(success=lambda: True)


@pytest.mark.asyncio
@pytest.mark.parametrize("flag,platform,expect_notice", [
    pytest.param("1", FEISHU_PLATFORM, False, id="feishu-flag-on-suppresses"),
    pytest.param(None, FEISHU_PLATFORM, True, id="feishu-flag-off-default-notifies"),
    pytest.param("1", Platform.TELEGRAM, True, id="telegram-flag-on-still-notifies"),
])
async def test_turnhold_deferred_notice_quiet_only_for_final_only_feishu(
        monkeypatch, tmp_path, flag, platform, expect_notice):
    """Regression (real 16:50:13 log): pre-agent session hygiene runs BEFORE the final-only
    quieting, so its turn-hold deferred notice could land mid-turn ahead of the final card. A
    flagged Feishu turn must stay silent until its one final send; flag off and non-Feishu
    platforms keep the notice. The bare re-raise and the flat retry-after cooldown are unchanged
    in every case (turn-hold expiry is an availability boundary, never a failure-streak one)."""
    from datetime import datetime

    from gateway.session import SessionEntry

    if flag is None:
        monkeypatch.delenv("FEISHU_FINAL_ONLY_CARD", raising=False)
    else:
        monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", flag)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)

    feishu_adapter, api = _feishu_adapter()
    telegram_adapter = _RecordingNoticeAdapter()
    # A bare runner is enough: the handler is called directly, and _delivery_adapter_for
    # resolves the primary adapter map (the feishu member is the plugin-minted one).
    runner = object.__new__(gateway.run.GatewayRunner)
    runner.adapters = {FEISHU_PLATFORM: feishu_adapter, Platform.TELEGRAM: telegram_adapter}

    cooldowns: list[tuple[str, float, object]] = []
    _real_record = gateway.run._record_hygiene_cooldown

    def _recording_record(gw, session_id, cooldown_seconds, error=None):
        cooldowns.append((session_id, cooldown_seconds, error))
        return _real_record(gw, session_id, cooldown_seconds, error)

    monkeypatch.setattr(gateway.run, "_record_hygiene_cooldown", _recording_record)

    source = SessionSource(
        platform=platform, chat_id="oc_hyg", chat_type="p2p", thread_id=None, user_id="ou_user",
    )
    session_entry = SessionEntry(
        session_key="agent:main:feishu:dm:oc_hyg:hyg-1", session_id="hyg-1",
        created_at=datetime.now(), updated_at=datetime.now(),
        platform=platform, chat_type="p2p",
    )
    attempt = SimpleNamespace(
        commit_fence=_CancelledFence(),
        future=asyncio.get_running_loop().create_future(),
        agent=SimpleNamespace(),  # the activity stamp is best-effort
        meta={},
        wait_started=time.monotonic() - 10.0,
    )
    attempt.future.set_result((None, None))  # (compressed, meta) — a worker that committed nothing

    _exc = gateway.run.HygieneTurnHoldExceeded("turn-hold budget 10.0s elapsed after 10.1s")
    _re_raised = None
    try:
        raise _exc  # the handler's bare raise needs its production except-context
    except gateway.run.HygieneTurnHoldExceeded:
        try:
            await runner._hmwa_hygiene_on_turn_hold(
                attempt, SimpleNamespace(), session_entry, session_entry.session_key, source, _exc)
        except gateway.run.HygieneTurnHoldExceeded as _re:
            _re_raised = _re

    assert _re_raised is _exc, "the bare re-raise must propagate the original exception"
    assert cooldowns, "the flat turn-hold retry-after cooldown is still recorded"
    assert cooldowns[0][:2] == ("hyg-1", gateway.run._HYGIENE_TURNHOLD_RETRY_SECONDS)
    assert "turn-hold" in str(cooldowns[0][2])
    if expect_notice:
        if platform is FEISHU_PLATFORM:
            assert len(api.calls) == 1, "flag off: the deferred notice still reaches the chat"
        else:
            assert len(telegram_adapter.warnings) == 1, "non-Feishu keeps the notice"
            assert telegram_adapter.warnings[0][0] == "oc_hyg"
            assert telegram_adapter.warnings[0][1], "a real notice text, not empty"
    else:
        assert api.calls == [], "final-only Feishu turn: nothing before the final card"
        assert telegram_adapter.warnings == []


# ── busy steer receipt vs. the final-only quiet turn (round 2a) ──────────────────────────


def _busy_runner(monkeypatch, tmp_path, adapter):
    """A bare GatewayRunner shaped for the busy steer path (the template of
    tests/gateway/test_busy_session_ack.py), with the config seams the busy ack reads
    pinned to inert values."""
    runner = object.__new__(gateway.run.GatewayRunner)
    runner.adapters = {adapter.platform: adapter}
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._draining = False
    runner._busy_input_mode = "steer"
    runner._busy_text_mode = "steer"
    runner.config = MagicMock()
    runner.config.thread_sessions_per_user = False
    runner.config.group_sessions_per_user = False
    runner.config.multiplex_profiles = False
    runner.session_store = None
    runner.hooks = SimpleNamespace(emit=AsyncMock())
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = True
    monkeypatch.setattr(runner, "_is_user_authorized", lambda _source: True)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_load_gateway_config", dict)
    return runner


@pytest.mark.asyncio
@pytest.mark.parametrize("flag,expect_ack", [
    pytest.param("1", False, id="feishu-flag-on-steers-silently"),
    pytest.param(None, True, id="feishu-flag-off-still-acks"),
])
async def test_busy_steer_receipt_suppressed_only_for_final_only_feishu(
        monkeypatch, tmp_path, flag, expect_ack):
    """Regression (real handler): a busy steer on a final-only Feishu turn delivers the input
    into the running turn yet sends NO "Steered into current run" receipt — and stamps no
    busy_ack_ts, which would debounce (swallow) the first real ack after the flag turns off.
    Flag off keeps the receipt; the steer itself is delivered in both cases."""
    monkeypatch.delenv("HERMES_GATEWAY_BUSY_STEER_ACK_ENABLED", raising=False)
    monkeypatch.delenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", raising=False)
    if flag is None:
        monkeypatch.delenv("FEISHU_FINAL_ONLY_CARD", raising=False)
    else:
        monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", flag)

    adapter = MagicMock()
    adapter.platform = FEISHU_PLATFORM
    adapter._send_with_retry = AsyncMock()
    runner = _busy_runner(monkeypatch, tmp_path, adapter)

    event = _event(chat_id="oc_busy", message_id="om_busy_1")  # Feishu p2p text "hi"
    sk = "agent:main:feishu:dm:oc_busy:busy-1"
    agent = MagicMock()
    agent.steer = MagicMock(return_value=True)
    agent.get_activity_summary.return_value = {}
    runner._running_agents[sk] = agent

    assert await runner._handle_active_session_busy_message(event, sk) is True

    # The steer itself is delivered in every case — the guard only owns the receipt.
    agent.steer.assert_called_once()
    assert agent.steer.call_args.args[0].endswith("hi")
    agent.interrupt.assert_not_called()

    if expect_ack:
        adapter._send_with_retry.assert_awaited_once()
        assert "Steered" in adapter._send_with_retry.call_args.kwargs["content"]
        assert runner._session_state(sk).turn.busy_ack_ts, "flag off still stamps the debounce ts"
    else:
        adapter._send_with_retry.assert_not_awaited()
        assert not runner._session_state(sk).turn.busy_ack_ts, \
            "final-only turn must not stamp busy_ack_ts (it would debounce a later real ack)"


# ── full turns through the REAL _run_agent chain (round 2c-1; fake agent + fake transport) ─


@pytest.mark.asyncio
async def test_gateway_turn_is_silent_until_final_when_flag_on(monkeypatch, tmp_path):
    """Flag on: the whole turn produces ZERO transport sends; the result carries a safe
    category-level activity snapshot (never tool names, previews or args)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    # Loud display settings that the final-only opt-in must override for this turn only.
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _NoiseAgent)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    result = await _run_turn(runner)

    assert result["final_response"] == FINAL_TEXT
    assert api.calls == [], f"expected zero sends during the turn, got {api.calls}"
    snapshot = result.get("_turn_final_activity")
    assert snapshot is not None, "final-only turn must stamp its activity snapshot on the result"
    assert snapshot["categories"] == {"terminal": 1, "web": 1, "files": 1, "feishu": 1}
    assert isinstance(snapshot["elapsed_seconds"], float)
    assert snapshot["elapsed_seconds"] >= 0.0
    # Privacy: nothing raw ever rides the snapshot.
    leaked = json.dumps(snapshot, ensure_ascii=False)
    for banned in ("web_search", "read_file", "feishu_doc_read", "secret internal query",
                   "/etc/passwd", "rm -rf", "question text", "internal reasoning text"):
        assert banned not in leaked, f"raw tool data leaked into the activity snapshot: {banned}"


@pytest.mark.asyncio
async def test_gateway_turn_keeps_interim_sends_when_flag_off(monkeypatch, tmp_path):
    """Flag off (default): nothing changes — tool progress still reaches the chat and no
    activity snapshot is stamped."""
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    monkeypatch.delenv("FEISHU_FINAL_ONLY_CARD", raising=False)
    _install_fake_agent(monkeypatch, _NoiseAgent)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    result = await _run_turn(runner)

    assert result["final_response"] == FINAL_TEXT
    assert api.calls, "flag off must keep the ordinary interim/progress sends"
    assert "_turn_final_activity" not in result


@pytest.mark.asyncio
async def test_gateway_activity_collector_is_per_turn(monkeypatch, tmp_path):
    """Per-turn isolation: turn A's tool tally never rides turn B, and a tool-free turn
    collects an empty snapshot (the card then has no details panel)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    _install_fake_agent(monkeypatch, _NoiseAgent)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    loud = await _run_turn(runner, message="do things", chat_id="oc_a", session="a")
    quiet = await _run_turn(runner, message="quiet", chat_id="oc_b", session="b")

    assert loud["_turn_final_activity"]["categories"] == {
        "terminal": 1, "web": 1, "files": 1, "feishu": 1}
    assert quiet["_turn_final_activity"]["categories"] == {}
    assert api.calls == []


@pytest.mark.asyncio
async def test_gateway_activity_collector_isolated_across_concurrent_turns(monkeypatch, tmp_path):
    """Two turns running at once keep separate tallies (no shared chat state)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    _install_fake_agent(monkeypatch, _NoiseAgent)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    results = await asyncio.gather(
        _run_turn(runner, message="do things", chat_id="oc_a", session="a"),
        _run_turn(runner, message="quiet", chat_id="oc_b", session="b"),
    )
    assert results[0]["_turn_final_activity"]["categories"] == {
        "terminal": 1, "web": 1, "files": 1, "feishu": 1}
    assert results[1]["_turn_final_activity"]["categories"] == {}
    assert api.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("progress_mode", ["off", "log"])
async def test_progress_disallowed_turn_is_quiet_without_recorder(monkeypatch, tmp_path, progress_mode):
    """tool_progress off/log (resolved BEFORE the final-only quieting zeroes the field): the
    turn stays fully quiet, but records no activity — the original settings never permitted
    progress, so the final card must carry no 执行详情 panel."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", progress_mode)
    _install_fake_agent(monkeypatch, _NoiseAgent)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    result = await _run_turn(runner, message="do things")

    assert result["final_response"] == FINAL_TEXT
    assert api.calls == [], "still quiet: final-only silence is unchanged"
    assert "_turn_final_activity" not in result, "no recorder when progress was never permitted"


@pytest.mark.asyncio
async def test_scheduled_heartbeat_turn_is_quiet_without_recorder(monkeypatch, tmp_path):
    """A scheduled heartbeat turn: same final-only silence, no recorder (proactive work shows
    no panel either)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    _install_fake_agent(monkeypatch, _NoiseAgent)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    result = await _run_turn(runner, message="do things", scheduled_heartbeat=True)

    assert result["final_response"] == FINAL_TEXT
    assert api.calls == []
    assert "_turn_final_activity" not in result


@pytest.mark.asyncio
async def test_muted_diagnostic_turn_is_quiet_without_recorder(monkeypatch, tmp_path):
    """A muted diagnostic wake: the turn is quiet AND unrecorded — the recorder gate honours
    mute_notification_reply, which is resolved inside build_turn_context."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    _install_fake_agent(monkeypatch, _NoiseAgent)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})
    monkeypatch.setattr(gateway.run_turn, "diagnostic_turn_muted", lambda *a, **k: True)

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    result = await _run_turn(runner, message="do things")

    assert result["final_response"] == FINAL_TEXT
    assert api.calls == []
    assert "_turn_final_activity" not in result
    assert result.get("_notification_reply_muted") is True


@pytest.mark.asyncio
async def test_final_only_turn_delivers_only_the_final_when_show_reasoning_on(monkeypatch, tmp_path):
    """show_reasoning on + flag on: the response the adapter cards — the card body AND its
    notification preview are both built from this text — carries the final answer only; the
    reasoning block is never prepended. Flag off (default) keeps the legacy prepend."""
    from datetime import datetime
    from unittest.mock import AsyncMock

    from gateway.session import SessionEntry

    def _turn(flag_on: bool):
        from unittest.mock import MagicMock

        monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1" if flag_on else "0")
        adapter, _api = _feishu_adapter()
        runner = _make_runner(adapter)
        runner.session_store = MagicMock()  # transcript persistence is not under test
        runner.hooks = SimpleNamespace(emit=AsyncMock())
        runner._is_session_run_current = lambda *_a, **_k: True
        source = SessionSource(
            platform=FEISHU_PLATFORM, chat_id="oc_1", chat_type="p2p", user_id="ou_user")
        session_entry = SessionEntry(
            session_key="agent:main:feishu:dm:oc_1:s1", session_id="s1",
            created_at=datetime.now(), updated_at=datetime.now(),
            platform=FEISHU_PLATFORM, chat_type="p2p",
        )
        event = MessageEvent(
            text="hi", message_type=MessageType.TEXT, message_id="om_in_1", source=source)
        prepared = gateway.run.GatewayRunner._PreparedTurn(
            history=[], context_prompt="", message_text="hi",
            persist_user_message="hi", persist_user_timestamp=None, persist_user_display_kind=None,
        )
        runner._hmwa_resolve_session = AsyncMock(return_value=(source, session_entry, session_entry.session_key))
        runner._hmwa_prepare_turn = AsyncMock(return_value=(prepared, None))
        runner._run_agent = AsyncMock(return_value={
            "final_response": FINAL_TEXT, "messages": [], "api_calls": 1, "failed": False,
            "last_reasoning": "内部推理：先查了三个文件。",
        })
        return runner, event, source, session_entry

    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})
    # show_reasoning on at the source _hmwa_prepend_reasoning reads (config-level, not the
    # ``_show_reasoning`` fallback: display defaults resolve False first).
    monkeypatch.setattr(gateway.run, "_load_gateway_config", lambda: {"display": {"show_reasoning": True}})

    runner, event, source, session_entry = _turn(flag_on=True)
    response = await runner._handle_message_with_agent(
        event, source, session_entry.session_key, 1)
    assert response == FINAL_TEXT, "final-only turn must deliver the final answer only"

    runner, event, source, session_entry = _turn(flag_on=False)
    response = await runner._handle_message_with_agent(
        event, source, session_entry.session_key, 1)
    assert "内部推理" in response, "flag off keeps the legacy reasoning prepend"
    assert response.endswith(FINAL_TEXT)


@pytest.mark.asyncio
async def test_live_card_turn_is_one_message_updated_in_place(monkeypatch, tmp_path):
    """Core v3 contract: a tool-using turn produces exactly ONE card message — created
    early, updated in place at least once while the agent works, then rewritten ONCE as
    the final (markdown + collapsed 执行详情). No other transport sends, ever."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _SlowToolAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    result = await _run_turn(runner)

    live_id = result.get("_turn_final_card_live_id")
    assert live_id == "om_new_1", "the turn's live card id must ride the result for the final rewrite"
    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, "exactly ONE card message is ever created"
    assert sent["patch"] >= 1, "a long working turn must refresh the card in place at least once"
    assert sent["update"] == 0, "a card rewrite is a PATCH, never the PUT update lane"
    # The create is reply-anchored to the triggering message, like every final-only send.
    first = api.calls[0]
    assert first["api"] == "reply" and first["request"].message_id == "om_trigger_1"
    assert first["request"].request_body.msg_type == "interactive"

    calls_before_final = len(api.calls)
    event, send_result = await _deliver_final(adapter, result)

    assert send_result.success is True
    assert len(api.calls) == calls_before_final + 1, "the final is ONE in-place rewrite, nothing else"
    final_call = api.calls[-1]
    assert final_call["api"] == "patch", "the final rewrites the live card, it never mints a message"
    assert final_call["request"].message_id == live_id
    assert getattr(final_call["request"].request_body, "msg_type", None) is None, \
        "a card rewrite carries content only, never msg_type"
    for call in api.calls:
        if call["api"] == "patch":
            assert call["request"].message_id == live_id, "every rewrite targets the same message"

    final_card = json.loads(final_call["request"].request_body.content)
    assert final_card["body"]["elements"] == [{"tag": "markdown", "content": FINAL_TEXT}], \
        "the final rewrite carries the answer alone: no details panel"

    # Never twice: a repeated final send on the same event is a no-op, not a second card.
    again, _ = await adapter.send_final_ledgered(event, "agent:main:feishu:dm:oc_1", FINAL_TEXT, {})
    assert again.success is True
    assert len(api.calls) == calls_before_final + 1


@pytest.mark.asyncio
async def test_live_card_lists_what_is_running_between_steps(monkeypatch, tmp_path):
    """User request (2026-12-26): the live card shows WHAT is executing, at the safe name
    level. While the first tool runs the card lists its label under 正在执行 and the section
    is the whole card below the status (the category counts that used to follow were removed
    on request); once it finishes the section says — (nothing running between steps). The
    labels come from the recorder's static table only — a raw tool name never appears."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _GapAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    result = await _run_turn(runner)
    live_id = result.get("_turn_final_card_live_id")
    assert live_id, "the tool-using turn must mint its live card"

    # While the tool runs (create, ~0.05 s into its 0.2 s): the running label — and nothing
    # else below it (no 已执行 counts: user request 2026-12-26).
    create_content = json.loads(api.calls[0]["request"].request_body.content)["body"]["elements"][0]["content"]
    create_lines = create_content.split("\n")
    assert create_lines[0].startswith("正在处理 · ")
    assert create_lines[2] == "**正在执行**"
    assert create_lines[3] == "- 执行命令", "the running tool's safe label"
    assert create_lines[3:] == ["- 执行命令"], "the running section is the LAST section: no count line"
    assert "×" not in create_content and "已执行" not in create_content

    # After the tool finished (updates during the quiet 0.5 s): the honest — line.
    patches = [json.loads(c["request"].request_body.content)
               for c in api.calls if c["api"] == "patch" and c["request"].message_id == live_id]
    assert patches, "a refresh must land while the turn is between steps"
    assert any("**正在执行**\n- —" in p["body"]["elements"][0]["content"] for p in patches), \
        "the between-steps state must say nothing is running"

    # Privacy: no raw tool name in ANY payload the card ever carried.
    for call in api.calls:
        payload = json.dumps(json.loads(call["request"].request_body.content), ensure_ascii=False)
        assert "terminal" not in payload


@pytest.mark.asyncio
async def test_live_card_lists_real_commands(monkeypatch, tmp_path):
    """v3.4 user request (2026-12-26): "我不是让你展示真实命令吗？你不需要展示命令的输出，
    但是你还是要展示你执行的命令". The live card lists the REAL command and search query
    (single-line, gated, redacted) while they run; NO tool output, stream text or interim
    prose ever appears; the final card's collapsed 执行详情 panel keeps the executed
    commands under the category counts."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _RealCommandAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    result = await _run_turn(runner)
    live_id = result.get("_turn_final_card_live_id")
    assert live_id, "the tool-using turn must mint its live card"

    calls_before_final = len(api.calls)
    intermediate = [json.loads(c["request"].request_body.content)
                    for c in api.calls[:calls_before_final]]
    assert intermediate, "the turn ran long enough to create and refresh its card"
    all_payloads = "\n".join(json.dumps(card, ensure_ascii=False) for card in intermediate)
    # The REAL command and the REAL query appear on the live card …
    assert "git status --short" in all_payloads
    assert "git log -1" in all_payloads
    assert "飞书 审批 API 文档" in all_payloads
    # … unfolded (never the "+ N command" preview fold), and never any tool OUTPUT,
    # stream delta, interim prose or the final answer itself.
    assert "+ 1 command" not in all_payloads
    for banned in ("部分答案预览", "让我先查一下", FINAL_TEXT):
        assert banned not in all_payloads, f"non-command text leaked onto the live card: {banned}"

    _evt, send_result = await _deliver_final(adapter, result)
    assert send_result.success is True
    final_card = json.loads(api.calls[-1]["request"].request_body.content)
    assert final_card["body"]["elements"] == [{"tag": "markdown", "content": FINAL_TEXT}], \
        "the final card is the answer alone: the commands lived on the live card only"


@pytest.mark.asyncio
async def test_live_card_rewrites_use_patch_not_put(monkeypatch, tmp_path):
    """Regression (gateway.log 2026-12-25 23:18:52): the live card IS created and found,
    but every in-place rewrite was rejected with ``[230001] invalid msg_type`` because it
    went out as PUT ``im.v1.message.update`` — that endpoint rejects interactive cards.
    One tool-using turn: every rewrite (intermediate refreshes AND the final) is a PATCH
    whose body carries the card JSON only (never msg_type), all rewrites target the same
    message id, exactly one card message is created, and the final payload is the final
    markdown plus the collapsed 执行详情 panel."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _SlowToolAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    result = await _run_turn(runner)
    live_id = result.get("_turn_final_card_live_id")
    assert live_id, "the tool-using turn must mint its live card"
    _event, send_result = await _deliver_final(adapter, result)
    assert send_result.success is True

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, "exactly ONE card message is ever created"
    assert sent["update"] == 0, "PUT im/v1/message.update never carries a card rewrite"
    rewrites = [c for c in api.calls if c["api"] == "patch"]
    assert len(rewrites) >= 2, "at least one intermediate refresh plus the final rewrite"

    for call in rewrites:
        request = call["request"]
        assert request.message_id == live_id, "every rewrite targets the same live card"
        body = request.request_body
        assert getattr(body, "msg_type", None) is None, \
            "a PATCH body is the card JSON only — a msg_type is the PUT shape the API rejects"
        card = json.loads(body.content)
        assert card["schema"] == "2.0"

    final_card = json.loads(rewrites[-1]["request"].request_body.content)
    assert final_card["body"]["elements"] == [{"tag": "markdown", "content": FINAL_TEXT}], \
        "the final rewrite carries the answer alone: no details panel"


@pytest.mark.asyncio
async def test_live_card_intermediate_layout_is_safe_status_line_only(monkeypatch, tmp_path):
    """Privacy of the live surface: every intermediate payload (create AND updates) shows
    only the status line, the 正在执行 section of safe labels, elapsed and category labels —
    no tool names, previews, args, commands, interim prose; no panel, no background_style
    (the panel is final-only)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _SlowToolAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    result = await _run_turn(runner)
    calls_before_final = len(api.calls)
    await _deliver_final(adapter, result)

    # The create lands while the first tool (terminal, 0.25 s) is still running: its card
    # already lists that tool's safe label under 正在执行, beside the category count line.
    create_content = json.loads(api.calls[0]["request"].request_body.content)["body"]["elements"][0]["content"]
    create_lines = create_content.split("\n")
    assert create_lines[0].startswith("正在处理 · ")
    assert "**正在执行**" in create_lines
    assert "- 执行命令" in create_lines, "the running tool's safe label must be listed"

    # Every payload the live card ever carried before the final rewrite: the create + the
    # throttled intermediate updates.
    for card in (json.loads(c["request"].request_body.content) for c in api.calls[:calls_before_final]):
        assert card["schema"] == "2.0"
        content = card["body"]["elements"][0]["content"]
        assert "正在处理" in content, "the live card always says it is working"
        assert "background_style" not in json.dumps(card)
        payload = json.dumps(card, ensure_ascii=False)
        for banned in ("rm -rf", "secret internal query", "/etc/passwd", "web_search",
                       "read_file", "terminal", "让我先查一下", "reasoning", "collapsible_panel",
                       "执行详情"):
            assert banned not in payload, f"raw data or final-only chrome leaked into the live card: {banned}"
        # Line shape after the status: one 正在执行 header and its bullet lines — nothing
        # else. The 已执行 count section is gone (user request 2026-12-26), so no count
        # line may come back under any snapshot.
        assert "已执行" not in content and "×" not in content, f"count section came back: {content!r}"
        seen_running_header = False
        for line in content.split("\n")[1:]:
            if line == "":
                continue
            if line == "**正在执行**":
                assert not seen_running_header, "one running section per card"
                seen_running_header = True
            else:
                assert seen_running_header, f"bullet before the running header, got: {line!r}"
                assert line.startswith("- "), f"only bullet lines after the status, got: {line!r}"


@pytest.mark.asyncio
async def test_live_card_throttle_collapses_a_burst_into_at_most_one_update(monkeypatch, tmp_path):
    """Five tool events inside one second → at most ONE in-place update (default 2s
    throttle window), and still exactly ONE card message."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _BurstAgent)
    _tighten_live_card_cadence(monkeypatch, create_delay=0.05, interval=2.0)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    result = await _run_turn(runner)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, "exactly one card message"
    assert sent["patch"] <= 1, f"burst of 5 events in 1s must yield at most one rewrite, got {sent['patch']}"
    assert result.get("_turn_final_card_live_id") == "om_new_1"


@pytest.mark.asyncio
async def test_fast_turn_never_mints_an_intermediate_card(monkeypatch, tmp_path):
    """A turn faster than the create debounce (default 1s, unpatched here): no card is
    ever created — the single final send is a FRESH card (the v2 shape)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _NoiseAgent)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    result = await _run_turn(runner)

    assert result.get("_turn_final_card_live_id") is None
    assert api.calls == [], "no intermediate message for a fast turn"

    _, send_result = await _deliver_final(adapter, result)
    assert send_result.success is True
    assert len(api.calls) == 1, "one fresh final card send, nothing else"
    assert api.calls[0]["request"].request_body.msg_type == "interactive"


@pytest.mark.asyncio
async def test_first_assistant_token_mints_the_live_card(monkeypatch, tmp_path):
    """A tool-free turn still gets its live card at the first assistant token (_thinking):
    a bare status line — no categories, no raw reasoning text — then the final rewrite."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _ThinkingOnlyAgent)
    _tighten_live_card_cadence(monkeypatch, create_delay=0.05)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    result = await _run_turn(runner)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, "the card exists after the first assistant token"
    card = json.loads(api.calls[0]["request"].request_body.content)
    content = card["body"]["elements"][0]["content"]
    assert content.startswith("正在处理 · ")
    assert "\n" not in content, "no categories on a tool-free turn"
    assert "internal reasoning" not in content

    _, send_result = await _deliver_final(adapter, result)
    assert send_result.success is True
    assert _counts(api)["patch"] == 1
    final_card = json.loads(api.calls[-1]["request"].request_body.content)
    assert final_card["body"]["elements"][0]["content"] == FINAL_TEXT
    assert len(final_card["body"]["elements"]) == 1, "no activity: no panel on the final either"


@pytest.mark.asyncio
async def test_failed_live_card_create_falls_back_to_one_fresh_final(monkeypatch, tmp_path):
    """A rejected live create (the first interactive send): no intermediate updates, no
    live id on the result — the final is sent as ONE fresh card (the v2 shape)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _SlowToolAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter(reject_interactive=1)
    runner = _make_runner(adapter)

    result = await _run_turn(runner)

    assert result.get("_turn_final_card_live_id") is None, "a failed create must not stamp a live id"
    sent = _counts(api)
    assert sent["patch"] == 0, "no in-place rewrites without a live card"
    assert sent["update"] == 0
    assert sent["create"] + sent["reply"] == 1, "exactly the rejected create attempt"

    _, send_result = await _deliver_final(adapter, result)

    assert send_result.success is True
    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 2, "one rejected create + ONE fresh final card"
    assert sent["patch"] == 0
    assert sent["update"] == 0
    final = api.calls[-1]["request"]
    assert final.request_body.msg_type == "interactive"
    assert json.loads(final.request_body.content)["body"]["elements"][0]["content"] == FINAL_TEXT


@pytest.mark.asyncio
async def test_final_on_a_stampless_event_mints_its_own_fresh_card(monkeypatch, tmp_path):
    """v3.3 review 2f: NO (chat_id, reply_to) fallback table. In a Feishu thread every message
    shares one ``reply_to`` (and unanchored events share ``(chat_id, None)``), so an anchor-keyed
    table would hand a LATER turn the card of an earlier one that never got its stamps (a fast
    sub-debounce turn, a busy clone, an interrupted close) and write B's answer onto A's card.
    The ONLY lane to the live card is the turn's own stamps; an event without them sends its own
    fresh final. Turn 1 mints its card (interrupted: closed, never rewritten); turn 2 — same
    chat, same thread, same reply anchor, sub-debounce fast — mints a FRESH card and never
    touches turn 1's."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _SlowToolAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    # Turn 1: long enough to mint the live card, then interrupted — no final rewrite, the card
    # is closed (已结束) exactly like close_final_card_live does for an interrupted queued handoff.
    result1 = await _run_turn(runner, chat_id="oc_thr", session="s1")
    live_id = result1.get("_turn_final_card_live_id")
    assert live_id, "the tool-using turn must mint its live card"
    await adapter.update_live_progress_card(
        message_id=live_id, activity=result1.get("_turn_final_activity"), closing=True)
    closed_patches = _counts(api)["patch"]
    assert closed_patches >= 1

    # Turn 2: same chat, same thread, SAME reply anchor (the triggering message id), fast —
    # stamps absent (sub-debounce: it minted no card of its own).
    fast = _event(chat_id="oc_thr", message_id="om_trigger_1")
    send_result, _ = await adapter.send_final_ledgered(
        fast, "agent:main:feishu:dm:oc_thr:s2", "第二回合的答复。", {}, reply_to="om_trigger_1")

    assert send_result.success is True
    final_call = api.calls[-1]
    assert final_call["api"] == "reply", \
        "a stamp-less event must mint its OWN fresh card, never patch a card it never owned"
    assert final_call["request"].request_body.msg_type == "interactive"
    card = json.loads(final_call["request"].request_body.content)
    assert card["body"]["elements"][0]["content"] == "第二回合的答复。"
    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 2, "turn 1's card + turn 2's own fresh card"
    # Turn 1's card is never patched again after its close: turn 2 never rewrites it.
    assert _counts(api)["patch"] == closed_patches, \
        "turn 2's final never rewrites turn 1's (closed) card"


@pytest.mark.asyncio
async def test_queued_chain_first_turn_rewrites_its_own_card(monkeypatch, tmp_path):
    """Review #9: a non-interrupted queued chain (/queue). The first turn's final used to be a
    close (已结束) + a fresh blank-event card — always two cards. Now the queued lane's own final
    send carries the first turn's live-card id and activity snapshot: ONE in-place rewrite of
    its own card with the answer and the 执行详情 panel; the follow-up turn mints its own."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _QueuedChainAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    sk = "agent:main:feishu:dm:oc_1:q1"
    queued = _event(chat_id="oc_1", message_id="om_queued_1")
    queued.text = "and then this"
    adapter._pending_messages[sk] = queued

    merged = await _run_turn(runner, session="q1")
    assert merged.get("final_response") == FINAL_TEXT, "the chain's terminal answer"

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 2, \
        "exactly two cards: the first turn's and the follow-up's — never a third for the close"
    first_live_id, second_live_id = "om_new_1", "om_new_2"

    # The first turn's final: ONE in-place rewrite of ITS card carrying its answer alone
    # (the queued lane's synthetic event carried the stamps).
    first_finals = [c for c in api.calls if c["api"] == "patch" and c["request"].message_id == first_live_id]
    assert first_finals, "the first turn's final rewrites its own live card"
    first_final_card = json.loads(first_finals[-1]["request"].request_body.content)
    assert first_final_card["body"]["elements"][0]["content"] == FINAL_TEXT
    assert first_final_card["body"]["elements"] == [{"tag": "markdown", "content": FINAL_TEXT}], \
        "the first turn's final card is its answer alone: no details panel"
    for call in first_finals:
        content = json.loads(call["request"].request_body.content)["body"]["elements"][0]["content"]
        assert "已结束" not in content, "the first turn's card is REWRITTEN, never closed"

    # The follow-up turn mints (and refreshes) its own distinct card.
    assert any(c["api"] == "patch" and c["request"].message_id == second_live_id for c in api.calls), \
        "the follow-up turn runs on its own card"
    assert sent["update"] == 0


@pytest.mark.asyncio
async def test_agent_exception_closes_the_live_card(monkeypatch, tmp_path):
    """Review #10a: a turn that exits through an exception never stamps its card — the cleanup
    path closes it to 已结束 instead of leaving a zombie 正在处理 card forever."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _ExplodingAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})

    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    with pytest.raises(RuntimeError, match="agent exploded"):
        await _run_turn(runner)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, "the live card exists"
    assert sent["patch"] >= 1
    closing = json.loads(api.calls[-1]["request"].request_body.content)
    assert "已中断" in closing["body"]["elements"][0]["content"], \
        "the abnormal exit rewrote the live card to its 已中断 terminal, never 正在处理"


@pytest.mark.asyncio
async def test_silent_turn_closes_the_live_card(monkeypatch):
    """Review #10b: a turn whose handler returns no response (intentional silence, a stale
    generation, a muted wake) never sends a final — the delivery lifecycle closes the turn's
    live card instead of leaving it mid-turn."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    async def silent_handler(event):
        return None

    adapter.set_message_handler(silent_handler)
    event = _event(ACTIVITY)
    event._hermes_final_card_live_id = "om_live_9"  # the stamps the settle handed back
    event._hermes_final_card_activity = ACTIVITY
    session_key = "agent:main:feishu:dm:oc_chat:sl1"

    await asyncio.wait_for(adapter._process_message_background(event, session_key), 10)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 0, "no final was ever sent"
    assert sent["patch"] == 1, "the lone transport call is the live card's close"
    closing = json.loads(api.calls[0]["request"].request_body.content)
    assert "已结束" in closing["body"]["elements"][0]["content"]
    assert api.calls[0]["request"].message_id == "om_live_9"


@pytest.mark.asyncio
async def test_reused_event_never_residues_final_card_attributes(monkeypatch):
    """Review #10c: the same event object run twice through the delivery lifecycle must not
    carry the first run's one-shot stamps into the second (a stale ``final_done`` would
    swallow the next reply; a stale live id would aim it at a retired card)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    replies = iter(["第一回合的答复。", "第二回合的答复。"])

    async def answering_handler(event):
        return next(replies)

    adapter.set_message_handler(answering_handler)
    event = _event(ACTIVITY)
    event._hermes_final_card_live_id = "om_live_9"   # the stamps settle handed back
    event._hermes_final_card_activity = ACTIVITY     # (round 1's own delivery state)
    session_key = "agent:main:feishu:dm:oc_chat:re1"

    await asyncio.wait_for(adapter._process_message_background(event, session_key), 10)
    sent_after_first = _counts(api)
    assert sent_after_first["patch"] == 1, "round 1 rewrote the live card with its final"
    # The lifecycle cleared the one-shot attributes the first delivery set/used — a reused
    # object carries none of them into its next run.
    for name in ("_hermes_final_card_live_id", "_hermes_final_card_activity",
                 "_hermes_final_card_final_done"):
        assert not hasattr(event, name), f"{name} survived the delivery lifecycle"

    # Round 2 on the SAME object: its reply is delivered fresh, not swallowed by the residue.
    await asyncio.wait_for(adapter._process_message_background(event, session_key), 10)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, "round 2 delivered its own fresh card"
    assert sent["patch"] == 1, "round 2 never touched round 1's retired card"
    fresh = json.loads(api.calls[-1]["request"].request_body.content)
    assert fresh["body"]["elements"][0]["content"] == "第二回合的答复。"

# ── adapter-side final delivery: the one card ───────────────────────────────────────────


@pytest.mark.asyncio
async def test_final_send_is_one_static_card_answer_only(monkeypatch):
    """Flag on: the final is ONE interactive send carrying the final markdown alone (the
    collapsed 执行详情 panel was removed on request, 2026-12-27)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    event = _event(ACTIVITY)
    result, _used = await adapter.send_final_ledgered(
        event, "agent:main:feishu:dm:oc_chat", FINAL_TEXT, {}, reply_to="om_in_1")

    assert result.success is True
    assert len(api.calls) == 1, "exactly one final send"
    api_name, request = _call(api)
    assert api_name == "reply", "reply/thread anchoring must be preserved on the card send"
    assert request.message_id == "om_in_1"
    assert request.request_body.msg_type == "interactive"

    card = json.loads(request.request_body.content)
    assert card["schema"] == "2.0"
    # Notification preview: the final answer itself, never panel details.
    assert card["config"]["summary"]["content"] == FINAL_TEXT
    elements = card["body"]["elements"]
    assert elements[0] == {"tag": "markdown", "content": FINAL_TEXT}
    # The 执行详情 panel is gone (user request 2026-12-27): the final card is the answer alone.
    assert elements == [{"tag": "markdown", "content": FINAL_TEXT}], "final markdown only: no details panel"
    dumped = json.dumps(card, ensure_ascii=False)
    for gone in ("collapsible_panel", "执行详情", "用时", "×", "执行命令"):
        assert gone not in dumped, f"the removed panel came back: {gone}"


@pytest.mark.asyncio
async def test_card_notification_preview_is_collapsed_single_line_final(monkeypatch):
    """A multi-line final sends ONE card whose config.summary.content is the single-line
    final preview — the folded lines (categories, counts, elapsed) never ride the notification."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    multi_line = "最终答复第一行：\n最终答复第二行。"
    event = _event(ACTIVITY)
    result, _ = await adapter.send_final_ledgered(event, "k", multi_line, {})

    assert result.success is True
    card = _sent_card(api)
    summary = card["config"]["summary"]["content"]
    assert summary == "最终答复第一行： 最终答复第二行。"
    assert "\n" not in summary
    for banned in ("执行命令", "检索浏览", "×", "用时", "执行详情"):
        assert banned not in summary


@pytest.mark.asyncio
async def test_gateway_snapshot_flows_to_the_card_through_the_event(monkeypatch):
    """Cross-contract: the snapshot the gateway stamps on the result reaches the adapter's
    card through the exact attribute ``attach_event_activity`` writes."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    from gateway.run_turn_final_card import attach_event_activity

    adapter, api = _feishu_adapter()
    event = _event()
    attach_event_activity(event, {"_turn_final_activity": ACTIVITY, "final_response": FINAL_TEXT})

    result, _ = await adapter.send_final_ledgered(event, "k", FINAL_TEXT, {})

    assert result.success is True
    card = _sent_card(api)
    assert card["body"]["elements"] == [{"tag": "markdown", "content": FINAL_TEXT}], \
        "the snapshot no longer renders anything on the final card: the answer alone"


@pytest.mark.asyncio
async def test_no_activity_no_panel(monkeypatch):
    """No tool activity → no details panel; the card is just the final markdown."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    # No snapshot at all (e.g. the queued lane's synthetic event) …
    event = _event()
    result, _ = await adapter.send_final_ledgered(
        event, "agent:main:feishu:dm:oc_chat", FINAL_TEXT, {})
    assert result.success is True
    card = _sent_card(api)
    assert len(card["body"]["elements"]) == 1
    assert card["body"]["elements"][0] == {"tag": "markdown", "content": FINAL_TEXT}

    # … and an empty activity snapshot behave the same way.
    adapter2, api2 = _feishu_adapter()
    event2 = _event({"categories": {}, "elapsed_seconds": 1.0})
    await adapter2.send_final_ledgered(event2, "k", FINAL_TEXT, {})
    card2 = _sent_card(api2)
    assert len(card2["body"]["elements"]) == 1


@pytest.mark.asyncio
async def test_card_payload_carries_no_raw_tool_data(monkeypatch):
    """Privacy (v3.4 semantics): the card may show the GATED single-line command/query
    details (that is the feature), but never a tool OUTPUT, an argument that never crossed
    the gate (browser_type's typed text), a raw tool name, a credential shape or interim
    prose — only category labels, counts, elapsed and the gated details."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    activity = {**ACTIVITY, "running": ["执行命令", "搜索网页"], "recent": ["执行命令", "搜索网页", "读取网页"],
                "running_details": [], "last_detail": "",
                "done_details": ["git status --short", "飞书 审批 API 文档"]}
    event = _event(activity)
    await adapter.send_final_ledgered(event, "k", FINAL_TEXT, {})

    payload = api.calls[0]["request"].request_body.content
    # The final card carries the answer alone (panel removed 2026-12-27): even the GATED
    # command details stay off it — they are shown on the LIVE card while the turn runs.
    for detail in ("git status --short", "飞书 审批 API 文档"):
        assert detail not in payload, f"command detail rode the final card: {detail}"
    # Never a tool output, an un-gated raw argument, a raw tool name or interim prose.
    for banned in ("web_search", "read_file", "terminal", "OUTPUT: 0 files changed",
                   "hunter2", "--password", "让我先查一下", "reasoning"):
        assert banned not in payload, f"raw data leaked into the card: {banned}"
    assert FINAL_TEXT in payload  # the answer itself is the body, of course


@pytest.mark.asyncio
async def test_rejected_card_falls_back_to_plain_final_once(monkeypatch):
    """A definitively rejected card send → the original plain final, exactly once, no
    second card attempt."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter(create_outcome="reject")

    event = _event(ACTIVITY)
    result, _ = await adapter.send_final_ledgered(event, "k", FINAL_TEXT, {}, reply_to=None)

    assert result.success is True
    assert len(api.calls) == 2, "one card attempt + one plain final, nothing more"
    first, second = _call(api, 0)[1], _call(api, 1)[1]
    assert first.request_body.msg_type == "interactive"
    assert second.request_body.msg_type == "text"
    assert FINAL_TEXT in second.request_body.content


@pytest.mark.asyncio
async def test_ambiguous_card_failure_never_double_sends(monkeypatch):
    """A network/timeout outcome (card may have landed): the card is attempted ONCE at the
    default send-attempt count (a retry would mint a fresh uuid and duplicate a card the
    server cannot dedupe) and the delivery fails for the ledger instead of re-sending —
    never a plain copy that could duplicate the card."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter(create_outcome="raise")

    event = _event(ACTIVITY)
    result, _ = await adapter.send_final_ledgered(event, "k", FINAL_TEXT, {})

    assert result.success is False
    assert len(api.calls) == 1, "no plain re-send after an ambiguous card outcome"


@pytest.mark.asyncio
async def test_flag_off_delivers_the_plain_final(monkeypatch):
    """Flag off (default): the base delivery path is untouched — plain text, no card."""
    monkeypatch.delenv("FEISHU_FINAL_ONLY_CARD", raising=False)
    adapter, api = _feishu_adapter()

    event = _event(ACTIVITY)  # a stashed snapshot must be ignored when the flag is off
    result, _ = await adapter.send_final_ledgered(event, "k", FINAL_TEXT, {})

    assert result.success is True
    assert len(api.calls) == 1
    assert _call(api)[1].request_body.msg_type == "text"


@pytest.mark.asyncio
async def test_oversize_final_falls_back_to_plain(monkeypatch):
    """A final too large for one card goes out through the plain chunking path."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    big = "长" * 6001
    event = _event(ACTIVITY)
    result, _ = await adapter.send_final_ledgered(event, "k", big, {})

    assert result.success is True
    assert len(api.calls) == 1
    assert _call(api)[1].request_body.msg_type == "text"


@pytest.mark.asyncio
async def test_ephemeral_final_skips_the_card(monkeypatch):
    """Ephemeral finals keep the base path (their TTL machinery owns the send)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    event = _event(ACTIVITY)
    result, _ = await adapter.send_final_ledgered(
        event, "k", FINAL_TEXT, {}, is_ephemeral_response=True)

    assert result.success is True
    assert _call(api)[1].request_body.msg_type == "text"


# ── card shape (unit) ─────────────────────────────────────────────────────────────────────


def test_build_final_only_card_shape():
    from feishu_plugin.final_only_card import build_final_only_card

    card = build_final_only_card(FINAL_TEXT, ACTIVITY)
    assert card["schema"] == "2.0"
    # Notification preview: the bounded single-line final answer — never empty config, never details.
    assert card["config"] == {"summary": {"content": FINAL_TEXT}}
    # The final card is the answer alone: no 执行详情 panel whatever the snapshot holds
    # (user request 2026-12-27). The activity argument is accepted and not rendered.
    assert card["body"]["elements"] == [{"tag": "markdown", "content": FINAL_TEXT}]
    assert "collapsible_panel" not in json.dumps(card)
    assert "background_style" not in json.dumps(card)
    for snapshot in (ACTIVITY, None, {"categories": {"martian_tool": 3}, "elapsed_seconds": 5},
                     {"categories": {"terminal": 9}, "elapsed_seconds": 3725,
                      "done_details": ["git status --short"], "running_details": ["rm -rf /"]}):
        variant = build_final_only_card("ok", snapshot)
        assert variant is not None
        assert variant["body"]["elements"] == [{"tag": "markdown", "content": "ok"}], snapshot
        dumped = json.dumps(variant, ensure_ascii=False)
        for gone in ("martian_tool", "git status --short", "rm -rf", "用时", "执行详情"):
            assert gone not in dumped, f"snapshot data rendered on the final card: {gone}"

    assert build_final_only_card("", ACTIVITY) is None
    assert build_final_only_card("x" * 6001, ACTIVITY) is None
    assert build_final_only_card("fine", None)["body"]["elements"] == [
        {"tag": "markdown", "content": "fine"}]


def test_config_summary_is_bounded_single_line_final_preview_only():
    """config.summary.content is the push/notification preview: a bounded SINGLE LINE of the
    final answer only — no panel details, counts or elapsed ever leak into the notification."""
    from feishu_plugin.final_only_card import (
        _MAX_SUMMARY_CHARS as MAX_SUMMARY, build_final_only_card,
    )

    multi_line = "第一行答复。\n第二行答复\t带制表符。\n\n第三行。"
    card = build_final_only_card(multi_line, ACTIVITY)
    summary = card["config"]["summary"]["content"]
    assert summary == "第一行答复。 第二行答复 带制表符。 第三行。", "newlines/tabs collapse to one line"
    for banned in ("执行命令", "检索浏览", "读写文件", "×", "用时", "执行详情"):
        assert banned not in summary, f"panel detail leaked into the notification preview: {banned}"

    # Hard bound: an over-long final truncates with an ellipsis inside the limit.
    long_final = "答" * 500
    bounded = build_final_only_card(long_final, ACTIVITY)["config"]["summary"]["content"]
    assert len(bounded) == MAX_SUMMARY
    assert bounded == "答" * (MAX_SUMMARY - 1) + "…"

    # No-activity card keeps the same summary (the panel is optional, the preview is not).
    bare = build_final_only_card(multi_line, None)
    assert bare["config"]["summary"]["content"] == summary


def test_panel_renderers_are_gone_with_the_panel():
    """The 执行详情 panel and everything only it used were removed together (2026-12-27):
    a leftover helper is a leftover way to put the panel back."""
    import feishu_plugin.final_only_card as mod

    for name in ("format_elapsed_seconds", "_activity_lines", "_PANEL_TITLE", "_MAX_DONE_DETAILS"):
        assert not hasattr(mod, name), name
    with open(mod.__file__, encoding="utf-8") as handle:
        assert not any("collapsible_panel" in line for line in handle)


# ── live card (v3): ONE card message, created early, updated in place ─────────────────────


def _tighten_live_card_cadence(monkeypatch, *, create_delay: float = 0.05, interval: float = 0.15):
    """Shrink the live-card cadence (read at open time) so slow-timing tests stay fast."""
    from gateway import run_turn_final_card
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_CREATE_DELAY_S", create_delay)
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_UPDATE_INTERVAL_S", interval)


def _live_card_controller(adapter, **kwargs):
    """The controller driven directly (the gateway wiring that creates it inside a real
    turn is round 2): a real recorder, always-current, immediate scheduling."""
    from gateway.run_turn_final_card import TurnFinalCardRecorder, TurnLiveCardController

    return TurnLiveCardController(
        adapter=adapter, chat_id=kwargs.get("chat_id", "oc_1"), reply_to=None, metadata=None,
        recorder=TurnFinalCardRecorder(),
        still_current=lambda: True, schedule=lambda coro: asyncio.ensure_future(coro),
        create_delay=kwargs.get("create_delay", 0.0), interval=kwargs.get("interval", 0.05))


async def _wait_for_card(controller, timeout: float = 5.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if controller.message_id:
            return controller.message_id
        await asyncio.sleep(0.01)
    raise AssertionError("the live card was never created")


@pytest.mark.asyncio
async def test_rejected_final_update_closes_the_live_card_then_sends_one_plain_text(monkeypatch):
    """Behaviour 6 (v1.1.1 port): a definitive rejection of the final's in-place update →
    the live card is closed to 已结束 FIRST (never left mid-turn as a zombie), then the
    original final text is sent as ONE plain message (never a second card attempt, never
    an update retry)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter(update_outcome="reject")

    event = _event(ACTIVITY)
    event._hermes_final_card_live_id = "om_live_9"
    result, _ = await adapter.send_final_ledgered(event, "k", FINAL_TEXT, {})

    assert result.success is True
    assert [c["api"] for c in api.calls] == ["patch", "patch", "create"], \
        "rejected rewrite + ONE close of the live card + one plain-text send"
    assert api.calls[0]["request"].message_id == "om_live_9"
    closing = json.loads(api.calls[1]["request"].request_body.content)
    assert api.calls[1]["request"].message_id == "om_live_9", "the close targets the abandoned card"
    assert "已结束" in closing["body"]["elements"][0]["content"], \
        "the refused card is closed, not left claiming 正在处理"
    assert api.calls[2]["request"].request_body.msg_type == "text", \
        "the degraded final is the ORIGINAL text, not a second card"
    assert json.loads(api.calls[2]["request"].request_body.content)["text"] == FINAL_TEXT


@pytest.mark.asyncio
async def test_ambiguous_final_update_never_double_sends(monkeypatch):
    """A network/timeout outcome on the final update (the card may hold the final): the
    delivery fails for the ledger — no fresh send, no plain copy, exactly one attempt."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter(update_outcome="raise")

    event = _event(ACTIVITY)
    event._hermes_final_card_live_id = "om_live_9"
    result, _ = await adapter.send_final_ledgered(event, "k", FINAL_TEXT, {})

    assert result.success is False
    assert [c["api"] for c in api.calls] == ["patch"], "exactly one rewrite attempt, nothing else"


@pytest.mark.asyncio
async def test_final_leaving_the_card_lane_closes_the_live_card(monkeypatch):
    """An uncardable final (oversize text) with a live card present: the card is closed to
    its terminal 已结束 state exactly once, then the plain final goes out normally."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    event = _event(ACTIVITY)
    event._hermes_final_card_live_id = "om_live_9"
    result, _ = await adapter.send_final_ledgered(event, "k", "长" * 6001, {})

    assert result.success is True
    assert [c["api"] for c in api.calls] == ["patch", "create"]
    closing = json.loads(api.calls[0]["request"].request_body.content)
    content = closing["body"]["elements"][0]["content"]
    assert "已结束" in content and "正在处理" not in content
    assert api.calls[1]["request"].request_body.msg_type == "text"  # the plain fallback lane

    # The card is closed exactly once: a repeated final send never rewrites it again.
    await adapter.send_final_ledgered(event, "k", "长" * 6001, {})
    assert _counts(api)["patch"] == 1


def test_build_progress_card_shape():
    from feishu_plugin.final_only_card import build_progress_card

    card = build_progress_card(ACTIVITY)
    assert card["schema"] == "2.0"
    assert card["config"]["summary"]["content"] == "正在处理"
    content = card["body"]["elements"][0]["content"]
    assert content.split("\n")[0] == "正在处理 · 1 分 3 秒"
    assert content == "正在处理 · 1 分 3 秒", "a snapshot without tool labels renders the bare status line: no counts"
    assert "×" not in content and "已执行" not in content, "no per-category counts (user request 2026-12-26)"
    assert "正在执行" not in content, "a snapshot without tool labels renders no running section"
    assert "collapsible_panel" not in json.dumps(card)  # the panel is final-only
    assert "background_style" not in json.dumps(card)

    closed = build_progress_card(ACTIVITY, closing=True)
    assert closed["config"]["summary"]["content"] == "已结束"
    assert closed["body"]["elements"][0]["content"] == "已结束 · 1 分 3 秒", \
        "a closed card is its status line alone: no running section, no counts"

    # No activity: the bare status line (assistant token before any tool).
    bare = build_progress_card(None)
    assert bare["body"]["elements"][0]["content"] == "正在处理 · 0 秒"

    # Unknown category keys are never rendered — raw or under a label.
    odd = build_progress_card({"categories": {"martian_tool": 3}, "elapsed_seconds": 5})
    assert odd["body"]["elements"][0]["content"] == "正在处理 · 5 秒"
    assert "martian_tool" not in json.dumps(odd, ensure_ascii=False)

    # The 正在执行 section: safe running labels as bullets after the status line — and the
    # section is the whole remainder (no counts after it); between steps the honest — line;
    # a closing card omits the section; a turn with no tool activity yet renders none (bare
    # status line, as above).
    running = build_progress_card({"categories": {"terminal": 1, "web": 1}, "elapsed_seconds": 3.0,
                                   "running": ["执行命令", "搜索网页"], "recent": ["执行命令", "搜索网页"]})
    running_lines = running["body"]["elements"][0]["content"].split("\n")
    assert running_lines == ["正在处理 · 3 秒", "", "**正在执行**", "- 执行命令", "- 搜索网页"]

    idle = build_progress_card({"categories": {"terminal": 2}, "elapsed_seconds": 4.0,
                               "running": [], "recent": ["执行命令"]})
    assert "**正在执行**\n- —" in idle["body"]["elements"][0]["content"]

    over = build_progress_card({"categories": {}, "elapsed_seconds": 1.0, "running": [], "recent": []})
    assert over["body"]["elements"][0]["content"] == "正在处理 · 1 秒", \
        "no tool ever started: the bare status line"

    closing = build_progress_card({"categories": {"terminal": 1}, "elapsed_seconds": 9.0,
                                   "running": ["执行命令"], "recent": ["执行命令"]}, closing=True)
    closing_content = closing["body"]["elements"][0]["content"]
    assert "正在执行" not in closing_content, "the turn is over: no running section on a closed card"
    assert closing_content == "已结束 · 9 秒", "a closed card is its status line alone"


def test_open_final_card_live_is_inert_without_live_card_seams(monkeypatch, tmp_path):
    """Duck-typed seam: adapters without the live-card methods (every non-Feishu platform)
    get no controller — the gateway never imports the plugin's card layout."""
    import asyncio as _asyncio

    from gateway.run_turn_final_card import close_final_card_live, open_final_card_live

    class _BareAdapter:  # a non-Feishu adapter shape: no live-card seams
        pass

    assert open_final_card_live(_BareAdapter(), SimpleNamespace()) is None
    assert open_final_card_live(None, SimpleNamespace()) is None

    # Legacy ctx doubles (no final_card_live attr) close as a no-op; note_progress with no
    # loop (the hop target is gone) is swallowed, never raised on the agent thread.
    _asyncio.run(close_final_card_live(SimpleNamespace()))

    adapter, _ = _feishu_adapter()
    ctx = SimpleNamespace(
        source=SessionSource(platform=FEISHU_PLATFORM, chat_id="oc_1", chat_type="p2p"),
        event_message_id="om_trigger_1", _status_thread_metadata=None,
        final_card_recorder=None, _run_still_current=lambda: True, _loop_for_step=None,
    )
    controller = open_final_card_live(adapter, ctx)
    assert controller is not None
    controller.note_progress()
    controller.stop()  # idempotent, safe before any task exists


# ── regression (v3.2): the gateway's plugin namespace is a SECOND module ───────────────────


class _FakeSdkRequest:
    """A built lark request object: plain field attributes (``builder()`` models the
    chainable SDK builder ``_sdk_build`` drives: ``builder().<field>(value)...build()``)."""

    def __init__(self, fields: dict):
        self.__dict__.update(fields)

    @classmethod
    def builder(cls):
        return _FakeSdkBuilder(cls)


class _FakeSdkBuilder:
    def __init__(self, request_cls):
        self._request_cls = request_cls
        self._fields: dict = {}

    def __getattr__(self, name):
        def setter(value):
            self._fields[name] = value
            return self
        return setter

    def build(self):
        return self._request_cls(self._fields)


class _RecordingPatchAPI:
    """``im.v1.message`` double: records every PATCHed request object, answers success."""

    def __init__(self):
        self.patched: list = []

    def patch(self, request) -> SimpleNamespace:
        self.patched.append(request)
        return SimpleNamespace(
            success=lambda: True, code=0, msg="ok",
            data=SimpleNamespace(message_id="om_new_1", parent_id=None),
        )


def _load_feishu_as_gateway_plugin() -> ModuleType:
    """Load the feishu plugin under the gateway's plugin namespace exactly the way
    ``hermes_cli/plugins_loader.py::_load_directory_module`` does (``hermes_plugins.<slug>``
    for the manifest key "feishu"): ``spec_from_file_location`` on ``__init__.py`` with the
    package path set, ``sys.modules`` populated. The adapter module this mints is a
    DIFFERENT object from the ``feishu_plugin.adapter`` this file imports — the production
    layout the v3.2 bug lived in."""
    module_name = "hermes_plugins.feishu"
    spec = importlib.util.spec_from_file_location(
        module_name, _FEISHU_PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(_FEISHU_PLUGIN_DIR)])
    module = importlib.util.module_from_spec(spec)
    module.__package__ = module_name
    module.__path__ = [str(_FEISHU_PLUGIN_DIR)]
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return sys.modules[f"{module_name}.adapter"]


def _restore_gateway_plugin_namespace(saved: dict) -> None:
    """Undo the gateway-layout load: drop the ``hermes_plugins.*`` sys.modules entries it
    added and restore any it replaced (the loader's own evict-on-reload behaviour), so the
    rest of the suite keeps importing the ``feishu_plugin`` modules."""
    for name in [n for n in sys.modules if n == "hermes_plugins" or n.startswith("hermes_plugins.")]:
        if name in saved:
            sys.modules[name] = saved[name]
        else:
            del sys.modules[name]


@pytest.mark.asyncio
async def test_update_card_content_builds_sdk_requests_from_the_gateway_plugin_module(monkeypatch):
    """Regression (agent.log 2026-12-26 14:05→15:29): the gateway loads this plugin as
    ``hermes_plugins.feishu`` (plugins_loader), and ``_load_lark_oapi`` binds the lark SDK
    names into THAT adapter module's globals. A card rewrite whose request classes came
    from any other copy of the file degrades to a SimpleNamespace the lark client rejects
    with ``'types.SimpleNamespace' object has no attribute 'token_types'``. The request
    classes must come from the module that defined the running adapter class
    (``_sdk_bound_facade`` walks ``type(self).__mro__``)."""
    saved = {n: m for n, m in sys.modules.items()
             if n == "hermes_plugins" or n.startswith("hermes_plugins.")}
    try:
        adapter_module = _load_feishu_as_gateway_plugin()
        from feishu_plugin import adapter as plain_adapter

        assert adapter_module is not plain_adapter, \
            "the gateway layout must mint a SECOND adapter module — the production shape"

        # What _load_lark_oapi does on a connected adapter: the SDK names land in the
        # GATEWAY module's globals, never in the plain-path copy.
        adapter_module.PatchMessageRequestBody = _FakeSdkRequest
        adapter_module.PatchMessageRequest = _FakeSdkRequest

        # feishu/adapter.py's own base list composes the mixin (round 2c-1); the running
        # class is still the gateway-layout adapter module's, so the bound request classes
        # must come from THERE.
        class _GatewayLayoutAdapter(adapter_module.FeishuAdapter):
            pass

        adapter = _GatewayLayoutAdapter(PlatformConfig(enabled=True, token="***"))
        api = _RecordingPatchAPI()
        adapter._client = SimpleNamespace(im=SimpleNamespace(v1=SimpleNamespace(message=api)))

        from feishu_plugin.final_only_card import build_progress_card

        result = await adapter.update_card_content("om_live_1", build_progress_card(ACTIVITY))

        assert result.success is True
        assert result.message_id == "om_live_1"
        assert len(api.patched) == 1
        request = api.patched[0]
        assert isinstance(request, _FakeSdkRequest), \
            "a card rewrite must carry the SDK-bound request class, never a SimpleNamespace"
        assert request.message_id == "om_live_1"
        assert isinstance(request.request_body, _FakeSdkRequest)
        assert json.loads(request.request_body.content)["schema"] == "2.0"
        assert getattr(request.request_body, "msg_type", None) is None, \
            "the PATCH body is the card JSON only, never a msg_type"
    finally:
        _restore_gateway_plugin_namespace(saved)


# ── v3.3 second-round fixes: in-flight races, degrades, exits, event reuse ────────────────


@pytest.mark.asyncio
async def test_create_in_flight_at_turn_end_is_waited_out_and_rewritten(monkeypatch):
    """Review #5: the create's HTTP is already on the wire when the turn ends. ``stop_and_wait``
    stops the LOOP (cancel lands on the shield, never on the request) and joins the request:
    the request task still records the minted message id, so the final PATCHes THAT card —
    no second card, no permanent 正在处理."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()
    from contextlib import suppress

    entered, release = asyncio.Event(), asyncio.Event()
    real_create = adapter.create_live_progress_card

    async def blocked_create(**kwargs):
        entered.set()
        await release.wait()  # the HTTP is slow: the turn ends while it is in flight
        return await real_create(**kwargs)

    adapter.create_live_progress_card = blocked_create
    controller = _live_card_controller(adapter)

    await controller._kick()  # starts the task the controller itself tracks/stops
    loop_task = controller._task
    await asyncio.wait_for(entered.wait(), 5)

    # The turn ends while the create is in flight: stop_and_wait cancels the loop, then waits.
    waiter = asyncio.create_task(controller.stop_and_wait(timeout=5))
    with suppress(asyncio.CancelledError):
        # stop() has cancelled the loop at the shield: the task ends cancelled, never hangs.
        await asyncio.wait_for(loop_task, 5)
    release.set()  # the Feishu answer arrives late
    await asyncio.wait_for(waiter, 5)

    assert controller.message_id == "om_new_1", \
        "the waited-out create still hands its message id to the final rewrite"

    # The final delivery rewrites THAT card: one card ever, one final PATCH, no fresh mint.
    event = _event(ACTIVITY)
    event._hermes_final_card_live_id = controller.message_id
    event._hermes_final_card_activity = ACTIVITY
    result, _ = await adapter.send_final_ledgered(event, "k", FINAL_TEXT, {})

    assert result.success is True
    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, "exactly ONE card message was ever created"
    assert sent["patch"] == 1, "the final is ONE in-place rewrite of the waited-out card"
    assert api.calls[-1]["request"].message_id == "om_new_1"
    final_card = json.loads(api.calls[-1]["request"].request_body.content)
    assert final_card["body"]["elements"][0]["content"] == FINAL_TEXT


@pytest.mark.asyncio
async def test_refresh_in_flight_lands_before_the_final_rewrite(monkeypatch):
    """Review #6: a 「正在处理」refresh already on the wire when the turn ends must land BEFORE
    the final rewrite — a late one would overwrite the answer back to 正在处理. The final PATCH
    strictly follows the lagging refresh, and the card's last content is the final answer."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()
    from contextlib import suppress

    from feishu_plugin.final_only_card import build_progress_card
    from gateway.run_turn_final_card import TurnFinalCardRecorder

    refresh_entered, refresh_release = asyncio.Event(), asyncio.Event()
    completed: list[str] = []  # transport completion order
    real_update_card = adapter.update_card_content

    async def traced_update_card(message_id, card):
        result = await real_update_card(message_id, card)
        completed.append("update_card_content")
        return result

    async def blocked_refresh(*, message_id, activity, closing=False):
        refresh_entered.set()
        await refresh_release.wait()  # the refresh HTTP is slow
        return await traced_update_card(message_id, build_progress_card(activity, closing=closing))

    adapter.update_card_content = traced_update_card
    adapter.update_live_progress_card = blocked_refresh
    recorder = TurnFinalCardRecorder()
    controller = _live_card_controller(adapter, interval=2.0)
    controller._recorder = recorder

    await controller._kick()  # starts the task the controller itself tracks/stops
    loop_task = controller._task
    for _ in range(200):
        if controller.message_id:
            break
        await asyncio.sleep(0.01)
    assert controller.message_id, "the live card was created"

    # New activity + the progress signal wake the loop immediately (the _kick fix): a refresh
    # goes out and blocks on the wire.
    recorder.note_tool_started("web_search")
    controller.note_progress()
    await asyncio.wait_for(refresh_entered.wait(), 5)

    # The turn ends while the refresh is in flight: stop_and_wait joins it FIRST.
    waiter = asyncio.create_task(controller.stop_and_wait(timeout=5))
    with suppress(asyncio.CancelledError):
        # stop() has cancelled the loop at the shield: the task ends cancelled, never hangs.
        await asyncio.wait_for(loop_task, 5)
    refresh_release.set()  # the lagging refresh returns now
    await asyncio.wait_for(waiter, 5)
    assert completed == ["update_card_content"], "the lagging refresh landed"

    # The final rewrite goes out strictly AFTER it, and the card ends on the final answer.
    event = _event(ACTIVITY)
    event._hermes_final_card_live_id = controller.message_id
    event._hermes_final_card_activity = ACTIVITY
    result, _ = await adapter.send_final_ledgered(event, "k", FINAL_TEXT, {})

    assert result.success is True
    assert completed == ["update_card_content", "update_card_content"], \
        "the final PATCH strictly follows the lagging refresh"
    final_call = api.calls[-1]
    assert final_call["api"] == "patch" and final_call["request"].message_id == "om_new_1"
    final_card = json.loads(final_call["request"].request_body.content)
    assert final_card["body"]["elements"][0]["content"] == FINAL_TEXT, \
        "the card's last content is the final answer, never a late 正在处理"


def test_kick_wakes_the_throttle_sleep_immediately():
    """The `_kick` fix: `note_progress` actually sets the wakeup, so a tool starting/finishing
    refreshes the card as soon as the throttle window opens — the signal never idles out the
    whole window (the old bug made note_progress a pure no-op after the first one)."""
    from gateway.run_turn_final_card import TurnLiveCardController

    controller = TurnLiveCardController(
        adapter=SimpleNamespace(), chat_id="oc", reply_to=None, metadata=None,
        recorder=SimpleNamespace(), still_current=lambda: True, schedule=None)
    asyncio.run(controller._kick())
    assert controller._wakeup is not None and not controller._wakeup.is_set()
    asyncio.run(controller._kick())
    assert controller._wakeup.is_set(), "a later signal must WAKE the running loop"
    controller.stop()


@pytest.mark.asyncio
async def test_oversize_card_bytes_close_the_live_card_then_plain(monkeypatch):
    """Review #8a: a final whose card JSON exceeds the UTF-8 PATCH byte budget (JSON escaping
    balloons a ≤6000-char text) leaves the card lane exactly like the character cap: the live
    card is closed to 已结束 first, then the plain chunked text goes out."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    # 2900 Chinese + 2900 control chars: len == 5800 < 6000, but json.dumps escapes each
    # control char to \uXXXX (6 bytes) → the serialized card blows the 24 KB budget.
    big = "结\x01" * 2900
    event = _event(ACTIVITY)
    event._hermes_final_card_live_id = "om_live_9"
    result, _ = await adapter.send_final_ledgered(event, "k", big, {})

    assert result.success is True
    assert [c["api"] for c in api.calls] == ["patch", "create"], \
        "close the live card, then ONE plain text send"
    closing = json.loads(api.calls[0]["request"].request_body.content)
    assert "已结束" in closing["body"]["elements"][0]["content"]
    assert api.calls[1]["request"].request_body.msg_type == "text"
    assert json.loads(api.calls[1]["request"].request_body.content)["text"] == big


@pytest.mark.asyncio
async def test_rejected_final_patch_logs_warning(monkeypatch, caplog):
    """Review #8b: a refused final PATCH is a WARNING (it costs the turn its single card), not
    an INFO chirp — the operator sees the degradation in the log."""
    import logging

    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter(update_outcome="reject")

    event = _event(ACTIVITY)
    event._hermes_final_card_live_id = "om_live_9"
    with caplog.at_level(logging.WARNING, logger="feishu_plugin.final_only_card"):
        result, _ = await adapter.send_final_ledgered(event, "k", FINAL_TEXT, {})

    assert result.success is True
    rejected = [r for r in caplog.records if "Live card final update rejected" in r.message]
    assert rejected and rejected[0].levelname == "WARNING"
    # Close-then-degrade still holds (the transport contract of the sibling test).
    assert [c["api"] for c in api.calls] == ["patch", "patch", "create"]
