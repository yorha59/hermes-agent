"""FEISHU_FINAL_ONLY_CARD on v1.1.1: the single card proven end to end (round 2c-2).

Every test here drives the REAL production chain — the session authority's admission/
settlement lanes, ``GatewayRunner._run_agent``, ``platforms/base.py``'s delivery lifecycle
and the plugin adapter's ``send_final_ledgered`` — with only the agent (a fake module swap)
and the Feishu HTTP client (a recording transport, reused from the carried suites) faked.
The harnesses are imported from the carried suites instead of copied:

* the authoritative-lane harness (a real ``SessionAuthority`` whose drain runs real
  ``_run_agent`` turns) from ``test_settled_waiter_delivery_stamps.py``;
* the full-turn runner + recording transport (create/reply/patch/update with switchable
  outcomes) from ``test_feishu_cardkit_final_card.py``;
* the interrupt copies and the main-handler exception harness from
  ``test_feishu_final_card_interrupt.py``.

Contents (PLAN §3.4 / §3.5 item 3):

* §1a the authoritative lane end to end — ``admit_native`` → ``execute_admission`` →
  ``settle_and_deliver`` → ``_resolve_settled_waiter`` → ``_process_message_background`` →
  ``send_final_ledgered``: one card, a redacted command line, no secret, no tool output,
  the final answer alone — plus the flag-off control (no card at all).
* §1b the "no second message" scenarios (busy steer, deferred compression notice,
  background-completion injection, concurrent chats + back-to-back), the pre-timeout
  inactivity warning (round 2c-3's scenario E) and the hygiene notice rail's
  compression-timeout sibling (round 2c-3's sweep), each with its flag-off control.
* §2 the eight interrupt exit paths (PLAN §3.4) through the real delivery lane, with the
  fixed reason sentence asserted and raw exception strings / file paths / ``Traceback``
  banned from the card.
* §4 the abandonment residue: a turn the GC closes mid-flight after its card landed
  (``testKNOWN_abandoned_turn_card_may_stay_processing``, strict xfail).
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import logging
import sys
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run  # module level: collection-time import, before the home_io_guard installs
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionEntry, SessionSource

# ── harness reuse (the carried suites own the doubles; import, do not copy) ─────────────

from tests.gateway.test_feishu_cardkit_final_card import (
    FINAL_TEXT as _FINAL,
    _CancelledFence,
    _counts,
    _deliver_final,
    _event,
    _feishu_adapter,
    _install_fake_agent,
    _make_runner,
    _run_turn,
    _tighten_live_card_cadence,
)
from tests.gateway.test_feishu_final_card_interrupt import (
    COPY_GENERIC,
    COPY_INTERRUPTED,
    COPY_LOOP_ERROR,
    COPY_MAX_TURNS,
    COPY_REPETITION,
    COPY_STREAM_FAILED,
    COPY_TIMEOUT,
    COPY_USER_STOP,
    _card_contents,
    _text_payloads,
)
from tests.gateway.test_settled_waiter_delivery_stamps import (
    FEISHU_PLATFORM,
    _authority_with_feishu,
    _drain_background,
    _feishu_adapter_with_transport,
    _feishu_event,
)

SECRET_COMMAND = 'curl -H "Authorization: Bearer sk-live-SECRET1234" https://internal.example/api/v2/jobs'
TOOL_OUTPUT_MARKER = "OUTPUT-MARKER-7c31e9a4"
REDACTED_SECRET = "sk-live-SECRET1234"


def _swap_agent(monkeypatch, agent_cls) -> None:
    """Point the authority harness's fake agent module at ``agent_cls``: ``_run_agent``
    imports ``run_agent.AIAgent`` at call time, so the swap applies per turn."""
    monkeypatch.setattr(sys.modules["run_agent"], "AIAgent", agent_cls)


# ── the fake agents (only the model is faked; every lane around them is real) ───────────


class _SecretToolAgent:
    """1a's turn: a terminal tool whose arguments carry a token-like value, a completed-tool
    event carrying the distinctive output marker in the preview position, one more tool, and
    the final answer. Long enough to mint and refresh the live card."""

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb:
            cb("tool.started", "terminal", SECRET_COMMAND, {"command": SECRET_COMMAND})
            time.sleep(0.3)  # health: allow HX013 -- the delay IS the behaviour under test: the turn must live long enough to mint and refresh its live card
            cb("tool.completed", "terminal", TOOL_OUTPUT_MARKER, None)
            cb("tool.started", "web_search", "query preview", {"query": "飞书 审批 API 文档"})
            time.sleep(0.3)  # health: allow HX013 -- the delay IS the behaviour under test: the second tool must outlive the create debounce and one refresh window
            cb("tool.completed", "web_search", None, None)
        return {"final_response": _FINAL, "messages": [], "api_calls": 2, "completed": True}


class _AnsweringAgent:
    """A slow tool turn whose final answer names the message it answers (scenario A/C/D need
    per-turn distinguishable answers). Deliberately has NO ``steer`` method: a busy steer on
    this agent falls back to queue (the production demote), so the queued input becomes its
    own later turn."""

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb:
            cb("tool.started", "terminal", "git status --short", {"command": "git status --short"})
            time.sleep(0.35)  # health: allow HX013 -- the delay IS the behaviour under test: the turn must be solidly mid-flight when the busy/queued input arrives
            cb("tool.completed", "terminal", None, None)
        return {"final_response": f"答复：{str(message)}", "messages": [], "api_calls": 1, "completed": True}


class _ToolUsingResultAgent:
    """Fires one tool event (mints the live card) then returns the class's result dict — the
    interrupted-result rows' agent."""

    result: dict = {"final_response": _FINAL, "messages": [], "api_calls": 2, "completed": True}

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb:
            cb("tool.started", "terminal", "ls -la", {})
            time.sleep(0.25)  # health: allow HX013 -- the delay IS the behaviour under test: long enough to mint the live card
        return dict(type(self).result)


class _ExplodingPathAgent(_ToolUsingResultAgent):
    """Mints the live card, then the agent thread raises an exception whose text carries a
    raw traceback with a file path and a secret — none of which may reach the card."""

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb:
            cb("tool.started", "terminal", "ls -la", {})
            time.sleep(0.25)  # health: allow HX013 -- the delay IS the behaviour under test: the card must be minted before the explosion
        raise RuntimeError(
            "agent exploded: secret detail sk-live-999\n"
            "Traceback (most recent call last):\n"
            '  File "/Users/leaky/hermes/gateway/run_turn.py", line 42, in _run_agent\n')


class _IdleAgent:
    """Row 5's agent: fires one tool event (mints the live card) then idles long past the
    inactivity timeout, reporting a stale activity snapshot so the REAL poll loop's timeout
    check fires (the production shape of a stuck turn)."""

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")

    def get_activity_summary(self):
        return {"seconds_since_activity": 999.0, "last_activity_desc": "long sleep",
                "api_call_count": 1, "max_iterations": 25}

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb:
            cb("tool.started", "terminal", "sleep 60", {})
        time.sleep(7.0)  # health: allow HX013 -- the delay IS the behaviour under test: the agent must outlive the 5s inactivity poll so the REAL timeout fires
        return {"final_response": _FINAL, "messages": [], "api_calls": 1, "completed": True}


def _failed_result_agent(result: dict) -> type:
    return type(f"_ResultAgent{abs(hash(json.dumps(result, sort_keys=True))) % 10000}",
                (_ToolUsingResultAgent,), {"result": result})


# ── small shared drivers ─────────────────────────────────────────────────────────────────


async def _wait_for(predicate, timeout: float = 10.0, what: str = "condition"):
    """Poll ``predicate`` (never a clock nap) until it holds or the deadline passes."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


def _running_agent_of(runner, session_key: str):
    """The session's registered running agent, or None (the state may not exist yet)."""
    state = runner._peek_session_state(session_key)
    return state.turn.agent if state is not None else None


def _interactive_sends(api) -> int:
    """The count of interactive (card) message sends — plain-text sends are excluded."""
    return sum(1 for call in api.calls
               if call["api"] in ("create", "reply")
               and getattr(call["request"].request_body, "msg_type", None) == "interactive")


def _plain_sends(api) -> list[str]:
    """Every plain (non-card) message body ever sent — text or Feishu ``post`` format — as raw
    strings (searchable: the post JSON embeds the wording)."""
    return [str(call["request"].request_body.content)
            for call in api.calls
            if call["api"] in ("create", "reply")
            and getattr(call["request"].request_body, "msg_type", None) != "interactive"]


def _terminal_content(api, live_id: str) -> str:
    """The LAST card content patched onto ``live_id`` ("" when it was never patched)."""
    for call in reversed(api.calls):
        if call["api"] == "patch" and call["request"].message_id == live_id:
            card = json.loads(call["request"].request_body.content)
            return card["body"]["elements"][0]["content"]
    return ""


def _all_payloads(api) -> str:
    """Every body the transport ever carried (cards and texts), as one searchable string."""
    return "\n".join(str(call["request"].request_body.content) for call in api.calls)


async def _busy_runner(monkeypatch, tmp_path, adapter):
    """The full-turn runner (the cardkit ``_make_runner`` shape) with the authorization /
    config seams the busy handler reads pinned to inert values, so the real
    ``_handle_active_session_busy_message`` can run against a live turn."""
    runner = _make_runner(adapter)
    runner._busy_input_mode = "steer"
    runner._busy_text_mode = "steer"
    monkeypatch.setattr(runner, "_is_user_authorized_for_source", lambda source, **_: True)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_load_gateway_config", dict)
    return runner


async def _turn_env(monkeypatch, tmp_path, agent_cls, adapter):
    """The standard full-turn environment (flag on, tightened cadence, fake agent)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, agent_cls)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})
    return _make_runner(adapter)


async def _authorize_for_busy(monkeypatch, runner):
    """Pin the busy handler's authorization/config seams to inert values so the REAL
    ``_handle_active_session_busy_message`` runs against a bare test runner."""
    monkeypatch.setattr(runner, "_is_user_authorized", lambda source, **_: True)
    monkeypatch.setattr(gateway.run, "_load_gateway_config", dict)


async def _run_lifecycle_turn(monkeypatch, tmp_path, agent_cls, *, update_outcome: str = "ok",
                              result_text: str = "", flag_on: bool = True):
    """A REAL ``_run_agent`` turn inside base.py's REAL delivery lifecycle
    (``_process_message_background`` → extract → ``_send_final_text`` → ``send_final_ledgered``).
    The handler mirrors ``_handle_message_with_agent``'s completion-lane stamp hand-off (the
    one line that matters for the card: ``attach_event_activity``); the turn, the classifier
    stamping inside it, the lifecycle and the final send are production code. Returns the
    recording transport."""
    if flag_on:
        monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    else:
        monkeypatch.delenv("FEISHU_FINAL_ONLY_CARD", raising=False)
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, agent_cls)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})
    adapter, api = _feishu_adapter(update_outcome=update_outcome)
    runner = _make_runner(adapter)

    async def _handler(event):
        from gateway.run_turn_final_card import attach_event_activity
        result = await _run_turn(runner, chat_id="oc_chat", session="lc1")
        attach_event_activity(event, result)
        return result.get("final_response") if isinstance(result, dict) else (result or "")

    adapter.set_message_handler(_handler)
    event = _event(chat_id="oc_chat", message_id="om_in_lc1")
    await asyncio.wait_for(
        adapter._process_message_background(event, "agent:main:feishu:dm:oc_chat:lc1"), 15)
    return api


async def _run_main_handler_turn(monkeypatch, tmp_path, agent_cls, *, create_outcome: str = "ok"):
    """The REAL gateway handler chain: ``_process_message_background`` →
    ``_handle_message_with_agent`` → the REAL ``_run_agent`` turn. Only turn preparation
    (session resolve/prepare) and hooks are stand-ins — the exception hand-off, the
    classifier, the live-card controller, the error reply and every delivery lane are
    production code. Returns the recording transport."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, agent_cls)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})
    adapter, api = _feishu_adapter(create_outcome=create_outcome)
    runner = _make_runner(adapter)
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner.session_store = MagicMock()  # transcript persistence is not under test
    runner._is_session_run_current = lambda *_a, **_k: True
    source = SessionSource(
        platform=FEISHU_PLATFORM, chat_id="oc_chat", chat_type="p2p", user_id="ou_user")
    session_entry = SessionEntry(
        session_key="agent:main:feishu:dm:oc_chat:mh", session_id="mh",
        created_at=datetime.now(), updated_at=datetime.now(),
        platform=FEISHU_PLATFORM, chat_type="p2p",
    )
    prepared = gateway.run.GatewayRunner._PreparedTurn(
        history=[], context_prompt="", message_text="hi",
        persist_user_message="hi", persist_user_timestamp=None, persist_user_display_kind=None,
    )

    async def _resolve_session(event, source=None, **_kw):
        return (source or _event(chat_id="oc_chat").source, session_entry,
                session_entry.session_key)

    async def _prepare_turn(*_a, **_kw):
        return prepared, None

    runner._hmwa_resolve_session = _resolve_session
    runner._hmwa_prepare_turn = _prepare_turn

    async def _gateway_handler(event):
        return await runner._handle_message_with_agent(
            event, source, session_entry.session_key, 1)

    adapter.set_message_handler(_gateway_handler)
    event = _event(chat_id="oc_chat", message_id="om_in_mh")
    await asyncio.wait_for(
        adapter._process_message_background(event, session_entry.session_key), 15)
    return api


def _assert_interrupted_terminal(api, *, reason: str):
    """The interrupted terminal contract: ONE card message, no plain-text fallback, the last
    card content says 已中断 + the fixed reason, never a raw exception, file path or
    traceback."""
    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, \
        f"exactly ONE card message — the terminal is a rewrite, got {api.calls}"
    assert sent["update"] == 0, "a card rewrite is a PATCH, never the PUT update lane"
    assert _text_payloads(api) == [], "no plain-text fallback ever fired (the card exists)"
    contents = _card_contents(api)
    assert contents, "the card was never rewritten"
    terminal = contents[-1]
    assert "已中断" in terminal, f"the terminal card must say 已中断, got: {terminal!r}"
    assert reason in terminal
    assert "正在处理" not in terminal
    for banned in ("Traceback", "RuntimeError", "/Users/", "sk-live", "secret", ".py"):
        assert banned not in terminal, f"raw failure payload leaked onto the card: {banned}"
    return terminal


# ── §1a the authoritative lane, end to end ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_authoritative_lane_single_card_end_to_end(tmp_path, monkeypatch):
    """PLAN §3.5 item 3, the authoritative lane: ``SessionAuthority.admit_native`` →
    ``execute_admission`` (the drain runs the turn on a restored copy) → ``settle_and_deliver``
    → ``_resolve_settled_waiter`` (hands the stamps back) → ``_process_message_background``
    → ``send_final_ledgered``. Only the Feishu HTTP client is faked. The whole turn produces
    exactly one card message; the intermediate card shows 正在处理 and the REDACTED command;
    neither the secret argument nor the tool's output ever appears; the final card is the
    answer alone."""
    from gateway import run_turn_final_card
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_CREATE_DELAY_S", 0.05)
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_UPDATE_INTERVAL_S", 0.15)
    adapter, api = _feishu_adapter_with_transport()
    authority = await _authority_with_feishu(tmp_path, monkeypatch, adapter)
    _swap_agent(monkeypatch, _SecretToolAgent)

    original = _feishu_event()
    await adapter.handle_message(original)
    await asyncio.wait_for(_drain_background(adapter), 25)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, \
        f"exactly ONE card message across the whole turn, got {api.calls}"
    assert sent["update"] == 0, "a card rewrite is a PATCH, never the PUT update lane"
    assert sent["patch"] >= 1, "the live card must be refreshed in place while the turn runs"

    # Privacy: the secret in the tool arguments and the tool's output marker never appear in
    # ANY body the transport carried (cards and texts alike).
    everything = _all_payloads(api)
    assert REDACTED_SECRET not in everything, "the tool argument's token leaked onto the wire"
    assert TOOL_OUTPUT_MARKER not in everything, "the tool's output leaked onto the wire"

    # The intermediate card: 正在处理 plus the REDACTED command line (masked token, real URL).
    create_card = json.loads(api.calls[0]["request"].request_body.content)
    create_content = create_card["body"]["elements"][0]["content"]
    assert create_content.startswith("正在处理"), "the live card always says it is working"
    some_intermediate = "\n".join(
        json.loads(c["request"].request_body.content)["body"]["elements"][0]["content"]
        for c in api.calls if c["api"] in ("create", "reply", "patch"))
    assert "Bearer ***" in some_intermediate, "the masked (redacted) command line must be shown"
    assert "internal.example/api/v2/jobs" in some_intermediate, \
        "the command's safe text stays visible after redaction"
    assert "飞书 审批 API 文档" in some_intermediate, "the second tool's gated query is listed"
    assert "background_style" not in some_intermediate

    # The final rewrite: the answer alone — no 执行详情, no category counts, no chrome.
    patches = [c for c in api.calls if c["api"] == "patch"]
    final_card = json.loads(patches[-1]["request"].request_body.content)
    assert final_card["body"]["elements"] == [{"tag": "markdown", "content": _FINAL}], \
        "the final rewrite carries the answer alone: no details panel"
    dumped = json.dumps(final_card, ensure_ascii=False)
    for gone in ("执行详情", "已执行", "×", "background_style", "collapsible_panel",
                 "正在处理", REDACTED_SECRET, TOOL_OUTPUT_MARKER):
        assert gone not in dumped, f"the final card must not carry {gone}"

    # The settle lane consumed its stamps: no registry residue, no one-shot stamps on the
    # waiter's own event (a reused object is clean).
    assert not getattr(authority, "delivery_stamps", None), \
        "settle's unified exit leaves no stamp record behind"
    for name in ("_hermes_final_card_live_id", "_hermes_final_card_activity",
                 "_hermes_final_card_final_done", "_hermes_final_card_interrupt_reason"):
        assert not hasattr(original, name), f"{name} survived the delivery lifecycle"


@pytest.mark.asyncio
async def test_authoritative_lane_flag_off_sends_no_card(tmp_path, monkeypatch):
    """1a's flag-off control: with FEISHU_FINAL_ONLY_CARD unset the SAME turn (same chain,
    same agent) sends no interactive card at all — no create, no patch — and the final text
    goes out as a normal plain message. A suppression test that would also pass with the
    feature removed proves nothing; this control proves the flag-on test bites."""
    from gateway import run_turn_final_card
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_CREATE_DELAY_S", 0.05)
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_UPDATE_INTERVAL_S", 0.15)
    adapter, api = _feishu_adapter_with_transport()
    await _authority_with_feishu(tmp_path, monkeypatch, adapter)
    monkeypatch.delenv("FEISHU_FINAL_ONLY_CARD", raising=False)
    _swap_agent(monkeypatch, _SecretToolAgent)

    original = _feishu_event()
    await adapter.handle_message(original)
    await asyncio.wait_for(_drain_background(adapter), 25)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] + sent["patch"] + sent["update"] > 0, \
        "the ordinary (flag off) turn still delivers its messages"
    for call in api.calls:
        body = call["request"].request_body
        assert getattr(body, "msg_type", None) != "interactive", \
            "flag off must never send an interactive card"
    texts = _text_payloads(api)
    assert texts, "the final goes out as a normal text message"
    assert any(_FINAL in text for text in texts), "the final answer is among the plain messages"
    assert not getattr(original, "_hermes_final_card_live_id", None)


# ── §1b scenario A: a second message while the turn is busy (steer) ─────────────────────


@pytest.mark.asyncio
async def test_scenario_a_busy_steer_queues_without_receipt_one_card_per_turn(
        tmp_path, monkeypatch):
    """Scenario A: the user sends a second message while the turn is busy (busy input mode
    ``steer``; the running agent has no steer seam, so the steer falls back to queue — the
    production demote). Exactly ONE card for the running turn, NO busy/steer receipt, and
    the queued input's own later turn gets its own single card, rewritten in place by the
    real queued lane (the stamps hand-off)."""
    adapter, api = _feishu_adapter()
    runner = await _turn_env(monkeypatch, tmp_path, _AnsweringAgent, adapter)
    await _authorize_for_busy(monkeypatch, runner)
    sk = "agent:main:feishu:dm:oc_a:a1"

    turn_task = asyncio.ensure_future(_run_turn(runner, message="first question",
                                                chat_id="oc_a", session="a1"))
    await _wait_for(lambda: any(c["api"] in ("create", "reply") for c in api.calls),
                    what="turn 1's live card")
    await _wait_for(lambda: _running_agent_of(runner, sk) is not None,
                    what="turn 1's running agent")

    second = _event(chat_id="oc_a", message_id="om_in_2")
    second.text = "second question"
    assert await runner._handle_active_session_busy_message(second, sk) is True
    from gateway.session_ingress_burst import busy_notices_sent
    await busy_notices_sent(adapter, runner._session_key_for_source(second.source))

    calls_after_busy = len(api.calls)
    assert calls_after_busy >= 1 and all(
        c["api"] in ("create", "reply", "patch") for c in api.calls), \
        "no busy/steer receipt was sent: the turn's own card traffic is all there is"
    assert not runner._peek_session_state(sk).turn.busy_ack_ts, \
        "final-only turn must not stamp busy_ack_ts (it would debounce a later real ack)"
    assert adapter._pending_messages.get(sk) is second, "the steer fell back to queue"

    merged = await asyncio.wait_for(turn_task, 20)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 2, \
        f"turn 1's card + the queued turn's own card — never a third, got {api.calls}"
    assert sent["update"] == 0
    assert _text_payloads(api) == [], "no busy/steer receipt, ever"

    # Turn 1's final: the real queued lane's first-response send rewrote ITS card in place.
    first_finals = [c for c in api.calls if c["api"] == "patch"
                    and c["request"].message_id == "om_new_1"]
    assert first_finals, "turn 1's final rewrites its own live card (the queued lane)"
    assert json.loads(first_finals[-1]["request"].request_body.content)["body"]["elements"] == [
        {"tag": "markdown", "content": "答复：first question"}]

    # The queued turn's final: its own card, its own answer.
    event, send_result = await _deliver_final(adapter, merged,
                                              final_text=merged.get("final_response", ""))
    assert send_result.success is True
    second_finals = [c for c in api.calls if c["api"] == "patch"
                     and c["request"].message_id == "om_new_2"]
    assert second_finals, "the queued turn's final rewrites its own live card"
    assert json.loads(second_finals[-1]["request"].request_body.content)["body"]["elements"] == [
        {"tag": "markdown", "content": "答复：second question"}]
    assert _counts(api)["create"] + _counts(api)["reply"] == 2, "no second message, ever"


@pytest.mark.asyncio
async def test_scenario_a_busy_receipt_is_sent_when_flag_off(tmp_path, monkeypatch):
    """Scenario A's flag-off control: the busy/steer receipt IS sent when the flag is off
    (the suppression is the feature's doing, not an accident of the scenario)."""
    monkeypatch.delenv("HERMES_GATEWAY_BUSY_STEER_ACK_ENABLED", raising=False)
    monkeypatch.delenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", raising=False)
    monkeypatch.delenv("FEISHU_FINAL_ONLY_CARD", raising=False)
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _AnsweringAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})
    adapter, api = _feishu_adapter()
    runner = await _busy_runner(monkeypatch, tmp_path, adapter)
    sk = "agent:main:feishu:dm:oc_a:a2"

    turn_task = asyncio.ensure_future(_run_turn(runner, message="first question",
                                                chat_id="oc_a", session="a2"))
    await _wait_for(lambda: _running_agent_of(runner, sk) is not None,
                    what="turn 1's running agent")

    second = _event(chat_id="oc_a", message_id="om_in_2")
    second.text = "second question"
    assert await runner._handle_active_session_busy_message(second, sk) is True
    from gateway.session_ingress_burst import busy_notices_sent
    await busy_notices_sent(adapter, runner._session_key_for_source(second.source))

    receipts = _plain_sends(api)
    assert receipts, "flag off: the busy/steer receipt IS sent"
    assert runner._peek_session_state(sk).turn.busy_ack_ts, "flag off still stamps the debounce ts"
    await asyncio.wait_for(turn_task, 20)


# ── §1b scenario B: compression deferred past the turn-hold ─────────────────────────────


def _turn_hold_attempt():
    """A turn-hold attempt in the deferred (non-fenced, already-cancelled) state — the shape
    ``_hmwa_hygiene_on_turn_hold`` unwinds when the commit fence cannot keep the worker."""
    attempt = SimpleNamespace(
        commit_fence=_CancelledFence(),
        future=asyncio.get_running_loop().create_future(),
        agent=SimpleNamespace(),  # the activity stamp is best-effort
        meta={},
        wait_started=time.monotonic() - 10.0,
    )
    attempt.future.set_result((None, None))
    return attempt


@pytest.mark.asyncio
async def test_scenario_b_turnhold_notice_suppressed_turn_stays_one_card(tmp_path, monkeypatch):
    """Scenario B: compression deferred past the turn-hold (``run_turn_hygiene``'s
    ``turnhold_deferred`` notice). The REAL ``_hmwa_hygiene_on_turn_hold`` runs while the
    turn is mid-flight: no notice lands in the chat, the bare re-raise and the cooldown are
    unchanged, and the turn still ends with exactly ONE card."""
    adapter, api = _feishu_adapter()
    runner = await _turn_env(monkeypatch, tmp_path, _AnsweringAgent, adapter)
    cooldowns: list[tuple] = []
    real_record = gateway.run._record_hygiene_cooldown

    def _recording_record(gw, session_id, cooldown_seconds, error=None):
        cooldowns.append((session_id, cooldown_seconds, error))
        return real_record(gw, session_id, cooldown_seconds, error)

    monkeypatch.setattr(gateway.run, "_record_hygiene_cooldown", _recording_record)

    sk = "agent:main:feishu:dm:oc_b:b1"
    turn_task = asyncio.ensure_future(_run_turn(runner, message="hold me",
                                                chat_id="oc_b", session="b1"))
    await _wait_for(lambda: any(c["api"] in ("create", "reply") for c in api.calls),
                    what="the live card")

    source = SessionSource(platform=FEISHU_PLATFORM, chat_id="oc_b", chat_type="p2p",
                           thread_id=None, user_id="ou_user")
    session_entry = SessionEntry(
        session_key=sk, session_id="b1", created_at=datetime.now(), updated_at=datetime.now(),
        platform=FEISHU_PLATFORM, chat_type="p2p",
    )
    exc = gateway.run.HygieneTurnHoldExceeded("turn-hold budget 10.0s elapsed after 10.1s")
    re_raised = None
    try:
        raise exc  # the handler's bare raise needs its production except-context
    except gateway.run.HygieneTurnHoldExceeded:
        try:
            await runner._hmwa_hygiene_on_turn_hold(
                _turn_hold_attempt(), SimpleNamespace(), session_entry, sk, source, exc)
        except gateway.run.HygieneTurnHoldExceeded as re:
            re_raised = re

    assert re_raised is exc, "the bare re-raise must propagate the original exception"
    assert cooldowns, "the flat turn-hold retry-after cooldown is still recorded"
    assert cooldowns[0][:2] == ("b1", gateway.run._HYGIENE_TURNHOLD_RETRY_SECONDS)
    assert _text_payloads(api) == [], "no turnhold_deferred notice ahead of the one card"
    assert all(c["api"] in ("create", "reply", "patch") for c in api.calls), \
        "nothing but the turn's own card traffic was sent"

    result = await asyncio.wait_for(turn_task, 20)
    event, send_result = await _deliver_final(adapter, result,
                                              final_text=result.get("final_response", ""))
    assert send_result.success is True
    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, "still exactly ONE card message"
    assert sent["update"] == 0
    final_card = json.loads([c for c in api.calls if c["api"] == "patch"][-1]
                            ["request"].request_body.content)
    assert final_card["body"]["elements"] == [{"tag": "markdown", "content": "答复：hold me"}]


@pytest.mark.asyncio
async def test_scenario_b_turnhold_notice_is_sent_when_flag_off(tmp_path, monkeypatch):
    """Scenario B's flag-off control: the ``turnhold_deferred`` notice IS sent when the flag
    is off (the real handler, the real adapter, the real transport)."""
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    monkeypatch.delenv("FEISHU_FINAL_ONLY_CARD", raising=False)
    _install_fake_agent(monkeypatch, _AnsweringAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})
    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)
    monkeypatch.setattr(gateway.run, "_load_gateway_config", dict)

    sk = "agent:main:feishu:dm:oc_b:b2"
    turn_task = asyncio.ensure_future(_run_turn(runner, message="hold me too",
                                                chat_id="oc_b", session="b2"))
    await _wait_for(lambda: _running_agent_of(runner, sk) is not None,
                    what="the running agent")

    source = SessionSource(platform=FEISHU_PLATFORM, chat_id="oc_b", chat_type="p2p",
                           thread_id=None, user_id="ou_user")
    session_entry = SessionEntry(
        session_key=sk, session_id="b2", created_at=datetime.now(), updated_at=datetime.now(),
        platform=FEISHU_PLATFORM, chat_type="p2p",
    )
    exc = gateway.run.HygieneTurnHoldExceeded("turn-hold budget 10.0s elapsed after 10.1s")
    try:
        raise exc
    except gateway.run.HygieneTurnHoldExceeded:
        with contextlib.suppress(gateway.run.HygieneTurnHoldExceeded):
            await runner._hmwa_hygiene_on_turn_hold(
                _turn_hold_attempt(), SimpleNamespace(), session_entry, sk, source, exc)

    notices = _text_payloads(api)
    assert notices, "flag off: the turnhold_deferred notice IS sent"
    assert all(notice.strip() for notice in notices)
    await asyncio.wait_for(turn_task, 20)


# ── §1b scenario E: the pre-timeout inactivity warning (round 2c-3) ────────────────────


@pytest.mark.asyncio
async def test_scenario_e_inactivity_warning_suppressed_turn_stays_one_card(tmp_path, monkeypatch):
    """Scenario E (round 2c-3): the REAL one-shot escalation in the inactivity poll loop
    (``_run_agent_await_turn_worker`` → ``_run_agent_inactivity_warning``) fires on an idle
    final-only turn with ``HERMES_AGENT_TIMEOUT_WARNING`` armed: no plain-text warning lands —
    the ONE live card stays the turn's only message — and the timeout itself still kills the
    turn and rewrites that card to 已中断 with the timeout sentence (interrupt row 5)."""
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT", "1")
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT_WARNING", "1")
    api = await _run_lifecycle_turn(monkeypatch, tmp_path, _IdleAgent)
    _assert_interrupted_terminal(api, reason=COPY_TIMEOUT)
    await asyncio.sleep(2.0)  # health: allow HX013 -- the timed-out worker thread must finish inside this test's loop so no pending task outlives it


@pytest.mark.asyncio
async def test_scenario_e_inactivity_warning_is_sent_when_flag_off(tmp_path, monkeypatch):
    """Scenario E's flag-off control: the same escalation with the flag off — the interim
    stuck warning IS sent as a plain text (the suppression is final-only-only)."""
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT", "1")
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT_WARNING", "1")
    api = await _run_lifecycle_turn(monkeypatch, tmp_path, _IdleAgent, flag_on=False)
    texts = _plain_sends(api)
    assert any("I seem to be stuck" in text for text in texts), \
        f"flag off: the interim inactivity warning IS sent, got {texts}"
    await asyncio.sleep(2.0)  # health: allow HX013 -- the timed-out worker thread must finish inside this test's loop so no pending task outlives it


# ── the round-2c-3 sweep: the hygiene notice rail (turn-hold's unguarded siblings) ─────


class _IdleTimeoutFence:
    """Duck-typed commit fence for ``_hmwa_hygiene_on_timeout``'s idle-timeout arm: not
    cancelled, not committing, ceiling not exhausted — record cooldown, notify, re-raise
    (the arm whose ``_hmwa_hygiene_notify`` call round 2c-2 left unguarded)."""

    is_cancelled = False
    commit_watermark_fenced = False
    commit_in_flight = False
    deadline_exceeded = False
    progress_observed = 4.0

    def try_cancel_before_commit(self):
        return False  # nothing to cancel → cancel_or_adopt falls through to the (done) future

    def seconds_since_progress(self):
        return 7.5


def _timeout_attempt():
    """A timed-out hygiene attempt in the same shape ``_turn_hold_attempt`` uses."""
    attempt = SimpleNamespace(
        commit_fence=_IdleTimeoutFence(),
        future=asyncio.get_running_loop().create_future(),
        agent=SimpleNamespace(),  # the activity stamp is best-effort
        meta={},
        wait_started=time.monotonic() - 10.0,
    )
    attempt.future.set_result((None, None))
    return attempt


def _timeout_hs():
    """Hygiene settings with the failure-cooldown streak disabled (this round tests the
    notice, not the cooldown persistence)."""
    return SimpleNamespace(failure_cooldown_seconds=-1, timeout_seconds=30.0,
                           total_ceiling_seconds=600.0)


@pytest.mark.asyncio
async def test_sweep_hygiene_timeout_notice_suppressed_turn_stays_one_card(tmp_path, monkeypatch):
    """The round-2c-3 sweep: the compression-timeout hygiene notice — the unguarded sibling
    of the 2c-2-guarded turn-hold notice on the same ``_hmwa_hygiene_notify`` rail — is
    likewise quiet for a final-only turn: no plain text ahead of the ONE card, the original
    exception re-raises, the turn still ends with exactly one card rewritten in place."""
    adapter, api = _feishu_adapter()
    runner = await _turn_env(monkeypatch, tmp_path, _AnsweringAgent, adapter)

    sk = "agent:main:feishu:dm:oc_hy:hy1"
    turn_task = asyncio.ensure_future(_run_turn(runner, message="squeeze me",
                                                chat_id="oc_hy", session="hy1"))
    await _wait_for(lambda: any(c["api"] in ("create", "reply") for c in api.calls),
                    what="the live card")

    source = SessionSource(platform=FEISHU_PLATFORM, chat_id="oc_hy", chat_type="p2p",
                           thread_id=None, user_id="ou_user")
    session_entry = SessionEntry(
        session_key=sk, session_id="hy1", created_at=datetime.now(), updated_at=datetime.now(),
        platform=FEISHU_PLATFORM, chat_type="p2p",
    )
    exc = TimeoutError("idle timeout while the summary model streamed nothing")
    re_raised = None
    try:
        raise exc  # the handler's bare raise needs its production except-context
    except TimeoutError:
        try:
            await runner._hmwa_hygiene_on_timeout(
                _timeout_attempt(), _timeout_hs(), session_entry, sk, source, exc)
        except TimeoutError as re:
            re_raised = re

    assert re_raised is exc, "the re-raise must propagate the original exception"
    assert _text_payloads(api) == [], "no compression-timeout notice ahead of the one card"
    assert all(c["api"] in ("create", "reply", "patch") for c in api.calls), \
        "nothing but the turn's own card traffic was sent"

    result = await asyncio.wait_for(turn_task, 20)
    _event, send_result = await _deliver_final(adapter, result,
                                              final_text=result.get("final_response", ""))
    assert send_result.success is True
    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, "still exactly ONE card message"
    assert sent["update"] == 0
    final_card = json.loads([c for c in api.calls if c["api"] == "patch"][-1]
                            ["request"].request_body.content)
    assert final_card["body"]["elements"] == [{"tag": "markdown", "content": "答复：squeeze me"}]


@pytest.mark.asyncio
async def test_sweep_hygiene_timeout_notice_is_sent_when_flag_off(tmp_path, monkeypatch):
    """The sweep's flag-off control: the same handler with the flag off — the
    compression-timeout notice IS sent (the rail guard is final-only-only)."""
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    monkeypatch.delenv("FEISHU_FINAL_ONLY_CARD", raising=False)
    _install_fake_agent(monkeypatch, _AnsweringAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})
    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)
    monkeypatch.setattr(gateway.run, "_load_gateway_config", dict)

    sk = "agent:main:feishu:dm:oc_hy:hy2"
    turn_task = asyncio.ensure_future(_run_turn(runner, message="squeeze me too",
                                                chat_id="oc_hy", session="hy2"))
    await _wait_for(lambda: _running_agent_of(runner, sk) is not None,
                    what="the running agent")

    source = SessionSource(platform=FEISHU_PLATFORM, chat_id="oc_hy", chat_type="p2p",
                           thread_id=None, user_id="ou_user")
    session_entry = SessionEntry(
        session_key=sk, session_id="hy2", created_at=datetime.now(), updated_at=datetime.now(),
        platform=FEISHU_PLATFORM, chat_type="p2p",
    )
    exc = TimeoutError("idle timeout while the summary model streamed nothing")
    try:
        raise exc
    except TimeoutError:
        with contextlib.suppress(TimeoutError):
            await runner._hmwa_hygiene_on_timeout(
                _timeout_attempt(), _timeout_hs(), session_entry, sk, source, exc)

    notices = _plain_sends(api)
    assert any("took too long, so I skipped it" in notice for notice in notices), \
        f"flag off: the compression-timeout notice IS sent, got {notices}"
    await asyncio.wait_for(turn_task, 20)


# ── §1b scenario C: a background process completion injected mid-turn ───────────────────


async def _bind_real_ingress(adapter, runner, tmp_path):
    """Wrap the harness's message handler with the REAL native ingress binding
    (``native_callback`` + the registered transport home): the first message's admission then
    commits the connector provenance a producer wake must borrow to join the route."""
    import weakref

    from gateway.session_ingress_context import native_callback, register_transport_home
    home = tmp_path.resolve()
    register_transport_home(runner, None, str(home))
    raw = adapter._message_handler

    async def _wrapped(event):
        event.source._transport_adapter_ref = weakref.ref(adapter)
        with native_callback(runner, event, home):
            return await raw(event)

    adapter.set_message_handler(_wrapped)


async def _inject_background_completion(runner, authority, adapter, first, *, text: str,
                                         process_id: str = "bg-proc-7"):
    """Inject a background process completion through the REAL ``run_notifications`` queued
    lane: the same call ``_inject_watch_notification`` makes when the authority serves the
    scope — ``admit_process_notice`` commits the internal wake behind the running turn
    (never interrupting it), exactly as the completion watcher does."""
    from gateway.session_automation import admit_process_notice
    from gateway.session_detached import route_entry

    key = runner.session_store._generate_session_key(first.source)
    entry = route_entry(authority, key)
    assert entry is not None, "turn 1's committed route must exist for the wake to borrow"
    wake_event = MessageEvent(
        text=text, message_type=MessageType.TEXT, source=first.source, internal=True,
        message_id=f"om_wake_{process_id}",
        metadata={"gateway_session_key": key, "gateway_session_id": entry.session_id,
                  "notification_origin": "process_registry_synthetic",
                  "notification_category": "result"})
    evt = {"type": "completion", "session_id": process_id, "started_at": 1790000000.0,
           "session_key": key, "platform": "feishu", "chat_id": first.source.chat_id,
           "chat_type": "p2p", "message_id": "om_in_1"}
    await asyncio.wait_for(
        admit_process_notice(runner, authority, adapter, wake_event, evt), 15)


@pytest.mark.asyncio
async def test_scenario_c_background_completion_injection_one_card_per_turn(
        tmp_path, monkeypatch):
    """Scenario C: a background process completion is injected while the turn runs (the
    ``run_notifications`` queued lane's real admission seam). No extra bubble at injection
    time; the queued wake runs as its own turn behind the running one and ends with its own
    single card rewritten in place."""
    from gateway import run_turn_final_card
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_CREATE_DELAY_S", 0.05)
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_UPDATE_INTERVAL_S", 0.15)
    adapter, api = _feishu_adapter_with_transport()
    authority = await _authority_with_feishu(tmp_path, monkeypatch, adapter)
    _swap_agent(monkeypatch, _AnsweringAgent)
    await _bind_real_ingress(adapter, authority.runner, tmp_path)

    first = _feishu_event(chat_id="oc_c", message_id="om_in_1")
    first.text = "first question"
    await adapter.handle_message(first)
    await _wait_for(lambda: any(c["api"] in ("create", "reply") for c in api.calls),
                    what="turn 1's live card")

    wake_text = "[IMPORTANT] 后台进程 #7 已完成（退出码 0）。"
    await _inject_background_completion(authority.runner, authority, adapter, first,
                                        text=wake_text)

    assert all(c["api"] in ("create", "reply", "patch") for c in api.calls), \
        "the injection itself sends no bubble: only turn 1's card traffic is on the wire"

    both_finals = lambda: (
        _terminal_content(api, "om_new_1") == "答复：first question"
        and _terminal_content(api, "om_new_2") == f"答复：{wake_text}")
    await _wait_for(both_finals, timeout=30, what="both turns' terminal rewrites")
    await asyncio.wait_for(_drain_background(adapter), 25)
    # The automation row's settle (an authority-owned task, not an adapter one) forgets its
    # captured stamps right after the delivery: wait that out, then assert zero residue.
    await _wait_for(lambda: not getattr(authority, "delivery_stamps", None),
                    timeout=10, what="the wake's settle to forget its stamps")

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 2, \
        f"one card per turn (turn 1 + the completion's own turn), got {api.calls}"
    assert sent["update"] == 0
    assert _text_payloads(api) == [], "every final is an in-place rewrite, never a text"
    assert _terminal_content(api, "om_new_1") == "答复：first question", \
        "turn 1's card ends on its own answer (the settle lane handed its stamps back)"
    assert _terminal_content(api, "om_new_2") == f"答复：{wake_text}", \
        "the completion's turn rewrites its OWN card with its own answer"
    assert not getattr(authority, "delivery_stamps", None)


@pytest.mark.asyncio
async def test_scenario_c_flag_off_delivers_plain_text_messages(tmp_path, monkeypatch):
    """Scenario C's flag-off control: with the flag off the same injection produces ordinary
    plain-message delivery (no interactive card, no in-place rewrite) — the single-card
    behaviour is the flag's doing."""
    from gateway import run_turn_final_card
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_CREATE_DELAY_S", 0.05)
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_UPDATE_INTERVAL_S", 0.15)
    adapter, api = _feishu_adapter_with_transport()
    authority = await _authority_with_feishu(tmp_path, monkeypatch, adapter)
    monkeypatch.delenv("FEISHU_FINAL_ONLY_CARD", raising=False)
    _swap_agent(monkeypatch, _AnsweringAgent)
    await _bind_real_ingress(adapter, authority.runner, tmp_path)

    first = _feishu_event(chat_id="oc_c", message_id="om_in_1")
    first.text = "first question"
    await adapter.handle_message(first)
    await _wait_for(lambda: any(c["api"] in ("create", "reply") for c in api.calls),
                    what="turn 1's first message")

    wake_text = "[IMPORTANT] 后台进程 #8 已完成（退出码 0）。"
    await _inject_background_completion(authority.runner, authority, adapter, first,
                                        text=wake_text, process_id="bg-proc-8")

    wake_answered = lambda: any("后台进程 #8" in text for text in _text_payloads(api))
    await _wait_for(wake_answered, timeout=30, what="the completion's plain-text answer")
    await asyncio.wait_for(_drain_background(adapter), 25)

    for call in api.calls:
        body = call["request"].request_body
        assert getattr(body, "msg_type", None) != "interactive", \
            "flag off: no interactive card is ever minted"
    texts = _text_payloads(api)
    assert texts, "flag off: the turns deliver ordinary text messages"
    assert wake_answered(), "the completion's turn answered through a normal message"


# ── §1b scenario D: two concurrent chats + two back-to-back messages in one ─────────────


@pytest.mark.asyncio
async def test_scenario_d_concurrent_chats_and_back_to_back_one_card_each(
        tmp_path, monkeypatch):
    """Scenario D: two different chats run concurrently AND the same chat gets two messages
    back to back. Every turn has exactly ONE card; no card is ever patched with another
    turn's content (each card's final body equals its own turn's answer)."""
    from gateway import run_turn_final_card
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_CREATE_DELAY_S", 0.05)
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_UPDATE_INTERVAL_S", 0.15)
    adapter, api = _feishu_adapter_with_transport()
    await _authority_with_feishu(tmp_path, monkeypatch, adapter)
    _swap_agent(monkeypatch, _AnsweringAgent)

    # Chat A, message 1 — the turn that will still be running when the rest arrive.
    first_a = _feishu_event(chat_id="oc_d1", message_id="om_d1_1")
    first_a.text = "chat A first"
    await adapter.handle_message(first_a)
    await _wait_for(lambda: any(c["api"] in ("create", "reply") for c in api.calls),
                    what="chat A turn 1's live card")

    # Chat A, message 2 (back to back: busy → queued behind turn 1), and chat B's turn
    # starting concurrently.
    second_a = _feishu_event(chat_id="oc_d1", message_id="om_d1_2")
    second_a.text = "chat A second"
    await asyncio.wait_for(adapter.handle_message(second_a), 15)

    chat_b = _feishu_event(chat_id="oc_d2", message_id="om_d2_1")
    chat_b.text = "chat B only"
    await adapter.handle_message(chat_b)

    await asyncio.wait_for(_drain_background(adapter), 30)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 3, \
        f"three turns, three cards — one per turn, got {api.calls}"
    assert sent["update"] == 0
    assert _text_payloads(api) == [], "no busy receipt, no extra bubble, no plain finals"

    finals: dict[str, str] = {}
    for call in api.calls:
        if call["api"] == "patch":
            card = json.loads(call["request"].request_body.content)
            finals[call["request"].message_id] = card["body"]["elements"][0]["content"]
    answers = {"答复：chat A first", "答复：chat A second", "答复：chat B only"}
    assert set(finals.values()) == answers, \
        f"each card's final body is its own turn's answer, got {finals}"
    assert len(finals) == 3, "every minted card was rewritten to a terminal"
    for content in finals.values():
        assert "正在处理" not in content, "no card is left mid-turn"


@pytest.mark.asyncio
async def test_scenario_d_flag_off_delivers_plain_text_messages(tmp_path, monkeypatch):
    """Scenario D's flag-off control: with the flag off the same concurrency delivers plain
    text finals — no card, no in-place rewrite (the single-card behaviour is the flag's)."""
    from gateway import run_turn_final_card
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_CREATE_DELAY_S", 0.05)
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_UPDATE_INTERVAL_S", 0.15)
    adapter, api = _feishu_adapter_with_transport()
    await _authority_with_feishu(tmp_path, monkeypatch, adapter)
    monkeypatch.delenv("FEISHU_FINAL_ONLY_CARD", raising=False)
    _swap_agent(monkeypatch, _AnsweringAgent)

    first_a = _feishu_event(chat_id="oc_d1", message_id="om_d1_1")
    first_a.text = "chat A first"
    await adapter.handle_message(first_a)
    await _wait_for(lambda: any(c["api"] in ("create", "reply") for c in api.calls),
                    what="chat A turn 1's first message")
    second_a = _feishu_event(chat_id="oc_d1", message_id="om_d1_2")
    second_a.text = "chat A second"
    await asyncio.wait_for(adapter.handle_message(second_a), 15)
    chat_b = _feishu_event(chat_id="oc_d2", message_id="om_d2_1")
    chat_b.text = "chat B only"
    await adapter.handle_message(chat_b)
    await asyncio.wait_for(_drain_background(adapter), 30)

    for call in api.calls:
        body = call["request"].request_body
        assert getattr(body, "msg_type", None) != "interactive", \
            "flag off: no interactive card is ever minted"
    texts = _text_payloads(api)
    assert texts, "flag off: every turn's final is an ordinary text message"
    assert any("chat A first" in text for text in texts)
    assert any("chat A second" in text for text in texts)
    assert any("chat B only" in text for text in texts)


# ── §2 the eight interrupt paths, end to end through the real delivery lane ─────────────
#
# PLAN §3.4 rows 1–5 (the result-classified exits) share one driver: the REAL ``_run_agent``
# turn classifies and stamps inside its own cleanup (``stamp_turn_result``), the REAL base.py
# lifecycle delivers the reply, and the plugin's ``send_final_ledgered`` rewrites the card.
# The result dicts carry raw failure payloads (tracebacks, file paths, secrets) that must
# never reach the card.

_INTERRUPT_ROWS = [
    pytest.param({"final_response": "⚠️ 回复异常中止", "messages": [], "api_calls": 2,
                  "completed": False, "failed": True, "failure_reason": "invalid_response"},
                 COPY_STREAM_FAILED, id="row1-stream-failed"),
    pytest.param({"final_response": "", "messages": [], "api_calls": 2, "completed": False,
                  "failed": True, "failure_reason": "invalid_response",
                  "error": "这条回复已停止：模型的正文陷入了循环\nTraceback: /Users/leaky/x.py"},
                 COPY_REPETITION, id="row1-repetition-loop"),
    pytest.param({"final_response": "", "messages": [], "api_calls": 6, "completed": False,
                  "failed": True, "failure_reason": "loop_error",
                  "turn_exit_reason": "repeated_outer_errors(6)"},
                 COPY_LOOP_ERROR, id="row2-outer-error-limit"),
    pytest.param({"final_response": "阶段总结…", "messages": [], "api_calls": 25,
                  "completed": False, "turn_exit_reason": "max_iterations_reached(25/25)"},
                 COPY_MAX_TURNS, id="row3-max-turns"),
    pytest.param({"final_response": "", "messages": [], "api_calls": 3, "completed": False,
                  "interrupted": True, "interrupt_message": "Stop requested"},
                 COPY_USER_STOP, id="row4-user-stop"),
    pytest.param({"final_response": "执行超时诊断行 /Users/leaky/timeout.py", "messages": [],
                  "api_calls": 3, "completed": False, "failed": True,
                  "failure_reason": "timeout"},
                 COPY_TIMEOUT, id="row5-inactivity-timeout"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("result, reason", _INTERRUPT_ROWS)
async def test_interrupt_rows_rewrite_card_through_real_delivery_lane(
        monkeypatch, tmp_path, result, reason):
    """Rows 1–5 through the real chain: the turn's own cleanup classifies and stamps the
    reason; base.py's real lifecycle hands the reply to ``send_final_ledgered``, which
    rewrites the ONE card to 已中断 with the fixed sentence — no raw payload on the wire."""
    api = await _run_lifecycle_turn(monkeypatch, tmp_path, _failed_result_agent(result))
    _assert_interrupted_terminal(api, reason=reason)


@pytest.mark.asyncio
async def test_interrupt_row5_real_inactivity_timeout_rewrites_card(tmp_path, monkeypatch):
    """Row 5 at its REAL production site: the inactivity watchdog/poll fires on an idle turn
    and ``_run_agent_timeout_result`` stamps ``failure_reason='timeout'`` — the classifier,
    the stamping and the delivery are all production code; only the agent is a fake that
    idles past the timeout."""
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT", "1")
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT_WARNING", "0")  # no stuck-warning text: the card is the only surface asserted
    api = await _run_lifecycle_turn(monkeypatch, tmp_path, _IdleAgent)
    _assert_interrupted_terminal(api, reason=COPY_TIMEOUT)
    await asyncio.sleep(2.0)  # health: allow HX013 -- the timed-out worker thread must finish inside this test's loop so no pending task outlives it


@pytest.mark.asyncio
async def test_interrupt_row4_stop_generation_invalidated_rewrites_card(tmp_path, monkeypatch):
    """Row 4's production arm: a /stop invalidates the session's run generation while the turn
    runs — the REAL handler's stale-generation branch stamps the manual-stop reason and
    returns no response, and base.py's no-response branch closes the turn's live card as the
    已中断 terminal. One card, one rewrite, no second message."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _AnsweringAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})
    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner.session_store = MagicMock()  # transcript persistence is not under test
    verdict = {"current": True}
    runner._is_session_run_current = lambda *_a, **_k: verdict["current"]
    source = SessionSource(platform=FEISHU_PLATFORM, chat_id="oc_chat", chat_type="p2p", user_id="ou_user")
    session_entry = SessionEntry(
        session_key="agent:main:feishu:dm:oc_chat:stopgen", session_id="stopgen",
        created_at=datetime.now(), updated_at=datetime.now(),
        platform=FEISHU_PLATFORM, chat_type="p2p",
    )
    prepared = gateway.run.GatewayRunner._PreparedTurn(
        history=[], context_prompt="", message_text="hi",
        persist_user_message="hi", persist_user_timestamp=None, persist_user_display_kind=None,
    )

    async def _resolve_session(event, source=None, **_kw):
        return (source, session_entry, session_entry.session_key)

    async def _prepare_turn(*_args, **_kw):
        return prepared, None

    runner._hmwa_resolve_session = _resolve_session
    runner._hmwa_prepare_turn = _prepare_turn

    async def _gateway_handler(event):
        async def _flip_when_card_lands():
            await _wait_for(lambda: any(c["api"] in ("create", "reply") for c in api.calls),
                            what="the live card to land")
            verdict["current"] = False  # the /stop's generation invalidation

        flipper = asyncio.ensure_future(_flip_when_card_lands())
        try:
            return await runner._handle_message_with_agent(
                event, source, session_entry.session_key, 1)
        finally:
            flipper.cancel()

    adapter.set_message_handler(_gateway_handler)
    event = _event(chat_id="oc_chat", message_id="om_in_stopgen")
    await asyncio.wait_for(
        adapter._process_message_background(event, session_entry.session_key), 20)

    _assert_interrupted_terminal(api, reason=COPY_USER_STOP)


@pytest.mark.asyncio
async def test_interrupt_row6_cancelled_while_create_in_flight_parks_terminal(
        tmp_path, monkeypatch):
    """Row 6 (the create-in-flight race) through the REAL turn: the turn is CANCELLED while
    its card create is still on the wire; ``close()`` joins it bounded, times out, parks the
    已中断 terminal, and the create task itself writes it once the wire answers — one card,
    no second message, no zombie 正在处理."""
    from gateway import run_turn_final_card
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _ToolUsingResultAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_JOIN_TIMEOUT_S", 0.15)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})
    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)
    real_create = adapter.create_live_progress_card
    entered = asyncio.Event()

    async def slow_create(**kwargs):
        entered.set()
        await asyncio.sleep(0.5)  # health: allow HX013 -- the delay IS the behaviour under test: the create must outlive close()'s bounded join so the parked terminal is exercised
        return await real_create(**kwargs)

    adapter.create_live_progress_card = slow_create
    turn = asyncio.ensure_future(_run_turn(runner))
    await asyncio.wait_for(entered.wait(), 5)
    turn.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await turn

    await _wait_for(lambda: _counts(api)["patch"] == 1,
                    what="the parked terminal to land once the create answers")

    _assert_interrupted_terminal(api, reason=COPY_INTERRUPTED)


@pytest.mark.asyncio
async def test_interrupt_row7_no_card_failure_exactly_one_plain_text(tmp_path, monkeypatch):
    """Row 7: the turn fails BEFORE any card exists (the create was refused) and exits
    through the REAL gateway handler chain (``_handle_message_with_agent``'s exception
    hand-off stamps the event; the outer delivery lane, not the turn's own cleanup, sends
    the terminal). Exactly ONE plain text ⚠️ 已中断 — the separate error notice stays
    silent."""
    api = await _run_main_handler_turn(monkeypatch, tmp_path, _ExplodingPathAgent,
                                        create_outcome="reject")
    sent = _counts(api)
    texts = _text_payloads(api)
    assert texts == [f"⚠️ 已中断：{COPY_GENERIC}"], \
        f"exactly ONE plain-text interrupt notice, got {texts}"
    assert sent["patch"] == 0, "no card existed, nothing was rewritten"
    interactive = [c for c in api.calls
                   if getattr(c["request"].request_body, "msg_type", None) == "interactive"]
    assert len(interactive) == 1, "the refused create attempt, never a minted card"
    assert sent["create"] + sent["reply"] == 2, "the refused create + the one notice, no more"
    for banned in ("Traceback", "/Users/", "sk-live-999", "secret", ".py"):
        assert banned not in texts[0], f"raw failure payload leaked into the notice: {banned}"


@pytest.mark.asyncio
async def test_interrupt_row8_refused_patch_warns_and_one_plain_text(
        tmp_path, monkeypatch, caplog):
    """Row 8: the interrupted turn's card rewrite is REFUSED by Feishu (the fake transport's
    definitive rejection). ONE WARNING + exactly one plain text ⚠️ 已中断 — never a second
    card, never silence."""
    with caplog.at_level(logging.WARNING, logger="feishu_plugin.final_only_card"):
        api = await _run_lifecycle_turn(monkeypatch, tmp_path, _failed_result_agent(
            {"final_response": "⚠️ 回复异常中止", "messages": [], "api_calls": 2,
             "completed": False, "failed": True, "failure_reason": "invalid_response"}),
            update_outcome="reject")
    rejected = [record for record in caplog.records
                if "interrupted PATCH rejected" in record.message]
    assert rejected and rejected[0].levelname == "WARNING", \
        "a refused interrupt PATCH is a WARNING (the degradation is visible to the operator)"
    sent = _counts(api)
    texts = _text_payloads(api)
    assert texts == [f"⚠️ 已中断：{COPY_STREAM_FAILED}"], \
        f"the degraded terminal is ONE plain text, got {texts}"
    patches = [c for c in api.calls if c["api"] == "patch"]
    assert patches, "the interrupted PATCH was attempted once"
    assert _interactive_sends(api) == 1, "the turn's one card; the notice is not a card"
    assert sent["update"] == 0


# ── §4 the abandonment residue (known, unfixed: v1.1.1 forbids await while closing) ──────


@pytest.mark.asyncio
@pytest.mark.xfail(strict=True, reason="v1.1.1 forbids await on the abandonment context")
async def testKNOWN_abandoned_turn_card_may_stay_processing(tmp_path, monkeypatch):
    """Round 2c-1's residual: the turn's coroutine is closed by the garbage collector after
    its card landed and with no Exception in flight (a bare GeneratorExit — the abandonment
    context). ``turn_card_abandon`` may only stop the lane (an await would turn the close
    into a failed turn), so the landed card can stay 正在处理. This test drives the real
    seam — a real ``_run_agent`` turn whose task loses its last reference mid-flight — and
    records the residue; it is expected to FAIL the no-mid-turn-card assertion."""
    from gateway import run_turn_final_card
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, _AnsweringAgent)
    _tighten_live_card_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})
    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)

    turn = asyncio.ensure_future(_run_turn(runner, chat_id="oc_ab", session="ab1"))
    await _wait_for(lambda: any(c["api"] in ("create", "reply") for c in api.calls),
                    what="the live card to land")
    # Drop every reference to the running turn's task and force the GC close of its
    # coroutine — exactly what the finalizer does to an unowned pending task.
    del turn
    gc.collect()
    await asyncio.sleep(0.4)  # health: allow HX013 -- the delay IS the behaviour under test: the abandoned lane's parked/stop work must settle before the card state is read

    cards = _card_contents(api)
    assert cards, "the card was created before the turn was abandoned"
    assert "正在处理" not in cards[-1], \
        "the abandoned turn's card stays mid-turn (the known residue)"
