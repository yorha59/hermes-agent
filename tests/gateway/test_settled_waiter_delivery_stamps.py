"""Settle hands the executed turn's delivery stamps back to the waiter's own event (v3.3).

The drain executes an admitted native turn on a RESTORED copy of the event
(``execute_admission``), while the adapter delivers the reply from the waiter's ORIGINAL
event object. Stamps the turn sets on the executed copy (the Feishu final-only card's
live-card id and activity snapshot) must be copied onto the original at settle, or the
adapter's final send mints a second card instead of rewriting the live one (production
2026-12-26 15:54–15:55, DM oc_61af9cb2…).
"""
import asyncio

import pytest

import gateway.run  # module level: collection-time import, before the home_io_guard installs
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
    assert set(original.__dict__) == stamped, "no stamp fields were invented on the delivering event"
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


# ── review #1/#2: the real authority + a real Feishu adapter, end to end ─────────────────

import json as _json
import sys
import time as _time
from types import MethodType, ModuleType, SimpleNamespace as _NS

from gateway.platforms.base import SendResult as _SendResult
from gateway.config import PlatformConfig as _PlatformConfig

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
    from plugins.platforms.feishu.adapter import FeishuAdapter
    adapter = FeishuAdapter(_PlatformConfig(enabled=True, token="***"))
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
        source=SessionSource(platform=Platform.FEISHU, chat_id=chat_id, chat_type="p2p",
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
    panels = [el for el in final_card["body"]["elements"] if el.get("tag") == "collapsible_panel"]
    assert panels and panels[0]["expanded"] is False, "the final card folds its 执行详情 panel"
    # This double fires the callback with EMPTY args (its 3rd positional is the preview slot,
    # which the gate never reads) — so the turn yields no command line and the panel is the
    # elapsed line alone. The preview text "rm -rf /" must NOT have become a command line.
    panel_md = panels[0]["elements"][0]["content"]
    assert panel_md.startswith("- 用时"), f"no args -> no command line; elapsed only, got: {panel_md!r}"
    assert "\n" not in panel_md and "rm -rf" not in panel_md and "×" not in panel_md, \
        "the preview slot never becomes a command line"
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
    panels = [el for el in final_card["body"]["elements"] if el.get("tag") == "collapsible_panel"]
    assert panels, "turn 2's final card keeps its 执行详情 panel"
    turn2_panel = panels[0]["elements"][0]["content"]
    assert turn2_panel.startswith("- 用时") and "\n" not in turn2_panel, \
        f"no args -> no command line; elapsed only, got: {turn2_panel!r}"
    assert "rm -rf" not in turn2_panel and "×" not in turn2_panel
    # No plain re-send and no PUT lane for either turn.
    assert sent["update"] == 0
    assert not getattr(authority, "delivery_stamps", None)
    # R5/R2: neither the waiting event nor its clone carries one-shot stamps afterwards.
    for target in (second,):
        for name in ("_hermes_final_card_live_id", "_hermes_final_card_activity",
                     "_hermes_final_card_final_done"):
            assert not hasattr(target, name)
