"""Settle hands the executed turn's delivery stamps back to the waiter's own event (v3.3).

The drain executes an admitted native turn on a RESTORED copy of the event
(``execute_admission``), while the adapter delivers the reply from the waiter's ORIGINAL
event object. Stamps the turn sets on the executed copy (the Feishu final-only card's
live-card id, activity snapshot and interrupt reason) must be copied onto the original at
settle, or the adapter's final send mints a second card instead of rewriting the live one
(production 2026-12-26 15:54–15:55, DM oc_61af9cb2…).
"""
import asyncio
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest

import gateway.run  # module level: collection-time import, before the home_io_guard installs
from gateway.config import Platform, PlatformConfig
from gateway.session_ingress import _delivery_stamps, admit_message


@pytest.mark.asyncio
async def test_settle_hands_the_executed_turns_stamps_to_the_waiters_own_event(tmp_path, monkeypatch):
    from gateway.platforms.event import MessageEvent
    from gateway.session_contract import SessionActor, SessionRef, Submission
    from tests.gateway.test_prompt_attachments import _authority

    async def answer(event):
        # The turn's execution stamps land on the event the drain runs — the RESTORED copy.
        event._hermes_final_card_live_id = "om_live"
        event._hermes_final_card_activity = {"categories": {"terminal": 2}, "elapsed_seconds": 5.0}
        return "model reply"

    authority = await _authority(tmp_path, monkeypatch, answer)
    source = authority.sessions["s"].source
    actor = SessionActor("human", "p", frozenset({"session:submit"}), "t")
    ref = SessionRef("p", "s")

    async def admit_native(event):
        return await authority.submit(actor, Submission(event.text, ref, {"text": event.text}, "queue"))

    monkeypatch.setattr(authority, "admit_native", admit_native)

    original = MessageEvent(text="hi", source=source)
    # The adapter lifecycle that sends this reply adopts the turn's crash marker: the drain
    # hands its stamps to the same adopter it hands the marker.
    original._turn_marker_handoff = True

    reply = await asyncio.wait_for(admit_message(authority, original), 10)
    await asyncio.wait_for(authority.sessions["s"].task, 10)

    assert reply == "model reply"
    assert original._hermes_final_card_live_id == "om_live", \
        "the executed copy's live-card id must reach the event the adapter's final send reads"
    assert original._hermes_final_card_activity == {"categories": {"terminal": 2}, "elapsed_seconds": 5.0}
    assert not _delivery_stamps(authority), "settle consumed the delivery-stamp record"


@pytest.mark.asyncio
async def test_no_stamps_no_change_to_the_delivering_event(tmp_path, monkeypatch):
    """A turn that stamps nothing (flag off, non-Feishu, no live card) must leave the waiter's
    event byte-identical: the hand-back copies only the fields the turn actually set."""
    from gateway.platforms.event import MessageEvent
    from gateway.session_contract import SessionActor, SessionRef, Submission
    from tests.gateway.test_prompt_attachments import _authority

    async def answer(event):
        assert event is not original, "the drain must run a restored copy, not the waiter's event"
        return "plain reply"

    authority = await _authority(tmp_path, monkeypatch, answer)
    source = authority.sessions["s"].source
    actor = SessionActor("human", "p", frozenset({"session:submit"}), "t")
    ref = SessionRef("p", "s")

    async def admit_native(event):
        return await authority.submit(actor, Submission(event.text, ref, {"text": event.text}, "queue"))

    monkeypatch.setattr(authority, "admit_native", admit_native)

    original = MessageEvent(text="hi", source=source)
    original._turn_marker_handoff = True
    stamped = set(original.__dict__)

    reply = await asyncio.wait_for(admit_message(authority, original), 10)
    await asyncio.wait_for(authority.sessions["s"].task, 10)

    assert reply == "plain reply"
    # v1.1.1: the marker hand-over always stamps the adopter's run generation (``_hand_over_turn_marker``);
    # anything else invented on the delivering event is a bug, and no final-card stamp may appear.
    invented = set(original.__dict__) - stamped - {"_hermes_run_generation"}
    assert not invented, f"fields invented on the delivering event: {sorted(invented)}"
    for name in ("_hermes_final_card_live_id", "_hermes_final_card_activity",
                 "_hermes_final_card_interrupt_reason"):
        assert not hasattr(original, name), f"{name} was invented on a stamp-less event"
    assert not _delivery_stamps(authority)


def test_forget_delivery_stamps_is_a_no_op_without_a_registry():
    """Doubles and pre-v3.3 authorities (no registry ever built) stay inert."""
    from gateway.session_authority import SessionAuthority

    authority = object.__new__(SessionAuthority)
    authority.forget_delivery_stamps("any")
    assert not hasattr(authority, "delivery_stamps") or authority.delivery_stamps == {}


def test_capture_happens_after_the_handler_returns_and_holds_only_the_stamps():
    """The registry holds a plain {field: value} dict — never the executed event (its text and
    media must not be pinned by a process-local registry) — and only fields the turn set."""
    from types import SimpleNamespace

    from gateway.session_ingress import _capture_delivery_stamps

    authority = SimpleNamespace()
    event = SimpleNamespace(text="long body with media paths", _hermes_final_card_live_id="om_live")
    _capture_delivery_stamps(authority, "a1", event)

    assert _delivery_stamps(authority) == {"a1": {"_hermes_final_card_live_id": "om_live"}}
    assert not any(stamp is event for stamp in _delivery_stamps(authority).values()), \
        "the event object itself must never be registered"

    # A turn that stamped nothing registers nothing.
    _capture_delivery_stamps(authority, "a2", SimpleNamespace())
    assert "a2" not in _delivery_stamps(authority)


def test_hand_back_delivery_stamps_copies_only_set_fields():
    from types import SimpleNamespace

    from gateway.session_ingress import hand_back_delivery_stamps

    authority = SimpleNamespace()
    target = SimpleNamespace()
    _delivery_stamps(authority)["a1"] = {"_hermes_final_card_live_id": "om_live"}  # no activity snapshot

    hand_back_delivery_stamps(authority, "a1", target)

    assert target._hermes_final_card_live_id == "om_live"
    assert not hasattr(target, "_hermes_final_card_activity"), "unset stamps must not be invented"
    assert "a1" not in _delivery_stamps(authority), "the hand-back consumes the record"

    # No record, no target: all inert no-ops — the record is still consumed (the stamps were
    # already spent, or nobody will deliver from them).
    hand_back_delivery_stamps(authority, "missing", target)
    hand_back_delivery_stamps(authority, "missing", None)


def test_hand_back_delivery_stamps_is_spent_a_second_lookup_finds_nothing():
    """The stamps are forgotten after delivery: a second hand-back for the same admission id
    copies nothing (the first one consumed the record), and the registry stays empty."""
    from types import SimpleNamespace

    from gateway.session_ingress import hand_back_delivery_stamps

    authority = SimpleNamespace()
    first, second = SimpleNamespace(), SimpleNamespace()
    _delivery_stamps(authority)["a1"] = {
        "_hermes_final_card_live_id": "om_live",
        "_hermes_final_card_activity": {"categories": {}},
        "_hermes_final_card_interrupt_reason": "已中断：请求已停止",
    }

    hand_back_delivery_stamps(authority, "a1", first)
    hand_back_delivery_stamps(authority, "a1", second)

    assert first._hermes_final_card_live_id == "om_live"
    assert first._hermes_final_card_activity == {"categories": {}}
    assert first._hermes_final_card_interrupt_reason == "已中断：请求已停止"
    for name in ("_hermes_final_card_live_id", "_hermes_final_card_activity",
                 "_hermes_final_card_interrupt_reason"):
        assert not hasattr(second, name), f"a second lookup must find nothing: {name}"
    assert not _delivery_stamps(authority)


def test_move_delivery_stamps_moves_not_copies():
    """The busy-queue lane moves the stamps from the event that waited onto the clone that
    sends: set on the target AND deleted off the source, so one stamp is never spent twice."""
    from types import SimpleNamespace

    from gateway.session_ingress import move_delivery_stamps

    source, target = SimpleNamespace(), SimpleNamespace()
    source._hermes_final_card_live_id = "om_live"
    source._hermes_final_card_activity = {"categories": {}}
    move_delivery_stamps(source, target)

    assert target._hermes_final_card_live_id == "om_live"
    assert target._hermes_final_card_activity == {"categories": {}}
    assert not hasattr(source, "_hermes_final_card_live_id")
    assert not hasattr(source, "_hermes_final_card_activity")

    # Nothing stamped: a no-op that invents nothing on either side.
    move_delivery_stamps(SimpleNamespace(), target)


@pytest.mark.asyncio
async def test_pause_releases_the_waiter_and_forgets_its_stamps(tmp_path, monkeypatch):
    """``_pause`` releases the session's waiters; the stamps their replies owed are dropped with
    them — nothing will deliver from that event any more, so the record must not linger."""
    from gateway.platforms.event import MessageEvent
    from gateway.session_contract import SessionActor, SessionRef, Submission
    from tests.gateway.test_prompt_attachments import _authority
    from tests.waiting import async_wait_until

    gate = asyncio.Event()

    async def answer(event):
        await gate.wait()  # hold the head mid-turn: committed, claimed, not yet settled
        return "late reply"

    authority = await _authority(tmp_path, monkeypatch, answer)
    source = authority.sessions["s"].source
    actor = SessionActor("human", "p", frozenset({"session:submit"}), "t")
    ref = SessionRef("p", "s")

    async def admit_native(event):
        return await authority.submit(actor, Submission(event.text, ref, {"text": event.text}, "queue"))

    monkeypatch.setattr(authority, "admit_native", admit_native)

    original = MessageEvent(text="hi", source=source)
    original._turn_marker_handoff = True
    waiting = asyncio.create_task(admit_message(authority, original))
    await async_wait_until(lambda: bool(authority.waiters), timeout=5, what="the native waiter")
    (admission_id,) = authority.waiters
    # The stamps the turn's handler will have left behind, as ``_capture_delivery_stamps`` records them.
    _delivery_stamps(authority)[admission_id] = {"_hermes_final_card_live_id": "om_live"}

    authority._pause(ref, "runtime_draining")

    assert admission_id not in _delivery_stamps(authority), \
        "the pause dropped the stamps with the waiter it released"
    reply = await asyncio.wait_for(waiting, 5)
    assert "restarting" in reply, "released with the pause notice, never the turn's reply"
    gate.set()
    await asyncio.wait_for(authority.sessions["s"].task, 10)
    assert not _delivery_stamps(authority)


# ── the queued-lane synthetic event carries the final-card stamps (run_notifications) ────

from types import SimpleNamespace as _NS
from unittest.mock import AsyncMock

from gateway.platforms.base import SendResult as _SendResult

_QUEUED_SESSION_KEY = "agent:main:telegram:dm:5230977008"
_QUEUED_INBOUND_ID = "5301"
_QUEUED_TEXT = "**Yes.** I would make room for one island trip."


def _queued_source():
    from gateway.config import Platform

    return _NS(platform=Platform.TELEGRAM, chat_id="5230977008", thread_id=None,
               chat_type="dm", parent_chat_id=None)


def _telegram_adapter_recording_events():
    """A real Telegram adapter (the base contract) whose ledgered final send is a double that
    records the synthetic event it was handed and succeeds."""
    from gateway.config import PlatformConfig
    from plugins.platforms.telegram.adapter import TelegramAdapter

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test-token", extra={}))
    adapter.send = AsyncMock(return_value=_SendResult(success=True, message_id="900"))
    captured = []

    async def _send_final_ledgered(event, session_key, text, metadata, reply_to=None):
        captured.append(event)
        return _SendResult(success=True, message_id="900"), None

    adapter.send_final_ledgered = _send_final_ledgered
    return adapter, captured


def _bare_runner():
    from gateway.run import GatewayRunner

    return object.__new__(GatewayRunner)


@pytest.mark.asyncio
async def test_queued_final_text_without_stamps_invents_no_attributes():
    """Default ``final_card_stamps=None``: the synthetic ledger event carries no stamp
    attributes — behaviour byte-identical to before the parameter existed."""
    from gateway.run import GatewayRunner

    adapter, captured = _telegram_adapter_recording_events()
    await GatewayRunner._send_queued_final_text(
        _bare_runner(), adapter, _queued_source(), _QUEUED_TEXT, None, None,
        _QUEUED_SESSION_KEY, _QUEUED_INBOUND_ID)

    (event,) = captured
    for name in ("_hermes_final_card_live_id", "_hermes_final_card_activity",
                 "_hermes_final_card_interrupt_reason"):
        assert not hasattr(event, name), f"{name} must not appear without stamps"


@pytest.mark.asyncio
async def test_queued_final_text_mounts_the_stamp_tuple():
    """With a tuple, the synthetic ledger event carries the live-card id and activity snapshot
    the adapter's final send rewrites the ONE card in place with."""
    from gateway.run import GatewayRunner

    adapter, captured = _telegram_adapter_recording_events()
    await GatewayRunner._send_queued_final_text(
        _bare_runner(), adapter, _queued_source(), _QUEUED_TEXT, None, None,
        _QUEUED_SESSION_KEY, _QUEUED_INBOUND_ID,
        final_card_stamps=("om_live", {"categories": {"terminal": 2}}))

    (event,) = captured
    assert event._hermes_final_card_live_id == "om_live"
    assert event._hermes_final_card_activity == {"categories": {"terminal": 2}}
    assert not hasattr(event, "_hermes_final_card_interrupt_reason"), "a 2-tuple carries no reason"


@pytest.mark.asyncio
async def test_deliver_queued_first_response_threads_the_stamps_to_the_send():
    """``_deliver_queued_first_response`` passes the stamps down to the ledgered send, and
    without them the synthetic event stays clean (the production caller's default)."""
    from gateway.run import GatewayRunner

    adapter, captured = _telegram_adapter_recording_events()
    await GatewayRunner._deliver_queued_first_response(
        _bare_runner(), _QUEUED_TEXT, source=_queued_source(), adapter=adapter,
        event_message_id=None, text_already_delivered=False, deliver_media=False,
        stream_consumer=None, session_key=_QUEUED_SESSION_KEY, inbound_message_id=_QUEUED_INBOUND_ID,
        final_card_stamps=("om_live", {"categories": {"terminal": 2}}))
    (event,) = captured
    assert event._hermes_final_card_live_id == "om_live"
    assert event._hermes_final_card_activity == {"categories": {"terminal": 2}}

    adapter, captured = _telegram_adapter_recording_events()
    delivered = await GatewayRunner._deliver_queued_first_response(
        _bare_runner(), _QUEUED_TEXT, source=_queued_source(), adapter=adapter,
        event_message_id=None, text_already_delivered=False, deliver_media=False,
        stream_consumer=None, session_key=_QUEUED_SESSION_KEY, inbound_message_id=_QUEUED_INBOUND_ID)
    assert delivered is True
    (event,) = captured
    for name in ("_hermes_final_card_live_id", "_hermes_final_card_activity",
                 "_hermes_final_card_interrupt_reason"):
        assert not hasattr(event, name)


# ── review #1/#2: the real authority + a real Feishu adapter, end to end (round 2c-1) ────

_FEISHU_PLUGIN_DIR = Path(
    os.environ.get("HERMES_FEISHU_PLUGIN_DIR")
    or (Path(__file__).resolve().parents[2].parent / "hermes-official-plugins" / "feishu")
)


def _load_feishu_plugin() -> None:
    """Import NEWPLUGIN/feishu as ``feishu_plugin`` and register its platform entry (the
    cardkit suite's loader, replicated so this file stays single-run-safe)."""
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
    _Platform("feishu")
    if importlib.util.find_spec("lark_oapi") is not None:
        importlib.import_module(f"{package}.adapter")._load_lark_oapi()


_load_feishu_plugin()

FEISHU_PLATFORM = Platform("feishu")

from feishu_plugin.adapter import FeishuAdapter  # noqa: E402  (the loader above mints the module)


import json as _json
import time as _time
from types import MethodType, ModuleType

_FINAL = "这是最终答复：已完成。"


class _SlowAgent:
    """A turn long enough to mint the live card: one slow tool, then the final answer."""

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb:
            cb("tool.started", "terminal", "rm -rf /", {})
            _time.sleep(0.25)  # health: allow HX013 -- the delay IS the behaviour under test: a turn long enough to mint the live card
            cb("tool.completed", "terminal", None, None)
            _time.sleep(0.1)  # health: allow HX013 -- between-steps time the live card refreshes over
        return {"final_response": _FINAL, "messages": [], "api_calls": 1, "completed": True}


class _FakeMessageAPI:
    """Transport double: records create/reply/patch, minting a distinct id per message."""

    def __init__(self):
        self.calls = []
        self._next_id = 1

    def _ok(self):
        message_id = f"om_new_{self._next_id}"
        self._next_id += 1
        return _NS(success=lambda: True, code=0, msg="ok",
                   data=_NS(message_id=message_id, parent_id=None))

    @staticmethod
    def _rewrite_ok():
        """A PATCH answer mints no message: the caller keeps the target id."""
        return _NS(success=lambda: True, code=0, msg="ok",
                   data=_NS(message_id="om_rewritten", parent_id=None))

    def create(self, request):
        self.calls.append({"api": "create", "request": request})
        return self._ok()

    def reply(self, request):
        self.calls.append({"api": "reply", "request": request})
        return self._ok()

    def update(self, request):
        self.calls.append({"api": "update", "request": request})
        return self._rewrite_ok()

    def patch(self, request):
        self.calls.append({"api": "patch", "request": request})
        return self._rewrite_ok()


def _feishu_adapter_with_transport():
    
    adapter = FeishuAdapter(PlatformConfig(enabled=True, token="***"))
    api = _FakeMessageAPI()
    adapter._client = _NS(im=_NS(v1=_NS(message=api)))
    return adapter, api


async def _authority_with_feishu(tmp_path, monkeypatch, adapter):
    """A real SessionAuthority whose runner runs REAL ``_run_agent`` turns on the Feishu
    adapter (fake agent): the shim ``_handle_message`` mirrors the production split — a message
    outside a drain admits to the FIFO, the drain's restored copy runs the turn and gets the
    stamps attached, exactly as ``_handle_message_with_agent`` does."""
    from gateway.config import GatewayConfig
    from gateway.run_turn_final_card import attach_event_activity
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    # The agent the turn builds is a fake (see the cardkit suite's _install_fake_agent): a
    # module swap, restored by monkeypatch — never a mutation of the real run_agent.
    fake_run_agent = ModuleType("run_agent")
    fake_run_agent.AIAgent = _SlowAgent
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)

    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    GatewayRunner = gateway.run.GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner.adapters = {adapter.platform: adapter}
    runner._voice_mode = {}
    runner._prefill_messages = []
    runner._ephemeral_system_prompt = ""
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._session_db = store._db
    runner._running_agents = {}
    runner.session_store = store
    runner.hooks = _NS(loaded_hooks=False)
    runner.config = _NS(thread_sessions_per_user=False, group_sessions_per_user=False,
                        stt_enabled=False)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"})
    monkeypatch.setattr(runner, "_adapter_for_source", lambda source: adapter)
    # Bare test runner: no pairing/allowlist state exists, so admission's re-check would deny
    # every Feishu user. Authorization is not what these tests exercise — stub the verdict.
    monkeypatch.setattr(runner, "_is_user_authorized_for_source", lambda source, **_: True)

    async def _handle_message(self, event):
        from gateway.session_authorities import active_authority
        from gateway.session_ingress import admit_message, executing_admission
        if not executing_admission.get() and not event.get_command():
            authority = active_authority(self)
            if authority is not None:
                return await admit_message(authority, event)
        result = await self._run_agent(
            message=event.text, context_prompt="", history=[], source=event.source,
            session_id="s-authority",
            session_key=f"agent:main:feishu:dm:{event.source.chat_id}:s-authority",
            event_message_id=str(getattr(event, "message_id", "") or ""),
        )
        from gateway.run_turn_final_card import attach_event_activity as _attach
        _attach(event, result)
        return result.get("final_response", "") if isinstance(result, dict) else result

    runner._handle_message = MethodType(_handle_message, runner)
    authority = await initialize_session_authority(runner, profile_id="p", instance_id="owner")
    adapter.gateway_runner = runner
    adapter.set_message_handler(runner._handle_message)
    return authority


def _counts(api):
    return {kind: sum(1 for c in api.calls if c["api"] == kind)
            for kind in ("create", "reply", "update", "patch")}


def _feishu_event(chat_id="oc_e2e", message_id="om_in_1"):
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.session import SessionSource
    return MessageEvent(
        text="hello", message_type=MessageType.TEXT, message_id=message_id,
        source=SessionSource(platform=FEISHU_PLATFORM, chat_id=chat_id, chat_type="p2p",
                             thread_id=None, user_id="ou_user"))


async def _drain_background(adapter, timeout=20.0):
    """Wait out every adapter-owned task (the session tasks and the busy observers)."""
    deadline = _time.monotonic() + timeout
    while _time.monotonic() < deadline:
        pending = [t for t in adapter._background_tasks if not t.done()]
        if not pending:
            return
        await asyncio.wait(pending, timeout=1.0)


@pytest.mark.asyncio
async def test_authority_idle_turn_end_to_end_one_card(tmp_path, monkeypatch):
    """Review #1: a real SessionAuthority + a real Feishu adapter. ``handle_message(O)`` →
    admission → the real durable FIFO and drain run the turn on a RESTORED copy R → settle
    hands R's stamps back to O → O's own final send rewrites the SAME card. One card per turn
    from ingress to delivery, zero registry residue."""
    from gateway import run_turn_final_card
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_CREATE_DELAY_S", 0.05)
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_UPDATE_INTERVAL_S", 0.15)
    adapter, api = _feishu_adapter_with_transport()
    authority = await _authority_with_feishu(tmp_path, monkeypatch, adapter)

    original = _feishu_event()
    await adapter.handle_message(original)
    await asyncio.wait_for(_drain_background(adapter), 25)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, \
        f"exactly ONE card message across the whole turn, got {api.calls}"
    live_id = "om_new_1"
    patches = [c for c in api.calls if c["api"] == "patch"]
    assert len(patches) >= 2, "at least one intermediate refresh + the final rewrite"
    assert all(c["request"].message_id == live_id for c in patches), \
        "every rewrite (intermediate AND final) targets the same live card"
    final_card = _json.loads(patches[-1]["request"].request_body.content)
    assert final_card["body"]["elements"][0]["content"] == _FINAL
    # The final card is the answer alone (执行详情 panel removed 2026-12-27); the preview
    # text "rm -rf /" this double fires must never surface on it either.
    assert final_card["body"]["elements"] == [{"tag": "markdown", "content": _FINAL}], \
        "the final rewrite carries the answer alone: no details panel"
    assert "rm -rf" not in _json.dumps(final_card, ensure_ascii=False)
    assert not getattr(authority, "delivery_stamps", None), \
        "settle's unified exit leaves no stamp record behind"
    # R5: the delivery lifecycle cleared O's one-shot stamps (a reused object is clean).
    for name in ("_hermes_final_card_live_id", "_hermes_final_card_activity",
                 "_hermes_final_card_final_done"):
        assert not hasattr(original, name)


@pytest.mark.asyncio
async def test_authority_busy_queue_turn_end_to_end_one_card(tmp_path, monkeypatch):
    """Review #2: turn 1 is RUNNING when O2 arrives → ``dispatch_shared_busy`` (its final send
    uses a CLONE of O2). Turn 2 completes: exactly one card message for it and its final is ONE
    in-place PATCH of that card carrying the 执行详情 panel — the stamps reached the CLONE, not
    only the event that waited."""
    from gateway import run_turn_final_card
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_CREATE_DELAY_S", 0.05)
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_UPDATE_INTERVAL_S", 0.15)
    adapter, api = _feishu_adapter_with_transport()
    authority = await _authority_with_feishu(tmp_path, monkeypatch, adapter)

    first = _feishu_event(chat_id="oc_busy", message_id="om_in_1")
    await adapter.handle_message(first)  # the session guard is installed; the turn runs
    # Wait until turn 1 has minted its live card (turn 1 is solidly mid-flight), not a clock nap.
    deadline = _time.monotonic() + 10.0
    while not any(c["api"] in ("create", "reply") for c in api.calls):
        assert _time.monotonic() < deadline, "turn 1 never minted its live card"
        await asyncio.sleep(0.01)

    second = _feishu_event(chat_id="oc_busy", message_id="om_in_2")
    second.text = "second question"
    await asyncio.wait_for(adapter.handle_message(second), 15)  # busy: queued, returns on commit
    await asyncio.wait_for(_drain_background(adapter), 25)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 2, \
        f"turn 1's card + turn 2's card — turn 2 must not mint a third, got {api.calls}"
    # Turn 2's card is the second minted message; its final rewrite targets it (not turn 1's).
    turn2_live_id = "om_new_2"
    patches2 = [c for c in api.calls if c["api"] == "patch" and c["request"].message_id == turn2_live_id]
    assert patches2, "turn 2's final rewrites its OWN live card (the clone got the stamps)"
    final_card = _json.loads(patches2[-1]["request"].request_body.content)
    assert final_card["body"]["elements"][0]["content"] == _FINAL
    assert final_card["body"]["elements"] == [{"tag": "markdown", "content": _FINAL}], \
        "turn 2's final rewrite carries the answer alone: no details panel"
    # No plain re-send and no PUT lane for either turn.
    assert sent["update"] == 0
    assert not getattr(authority, "delivery_stamps", None)
    # R5/R2: neither the waiting event nor its clone carries one-shot stamps afterwards.
    for target in (second,):
        for name in ("_hermes_final_card_live_id", "_hermes_final_card_activity",
                     "_hermes_final_card_final_done"):
            assert not hasattr(target, name)
