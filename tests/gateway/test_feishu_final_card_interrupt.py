"""FEISHU_FINAL_ONLY_CARD interrupts: an abnormal turn never leaves its ONE card mid-turn.

Contract under test (the 2026-12-30 production incident: a turn ended abnormally and its live
card stayed ``正在处理`` forever with no notice in the chat):

* ``classify_turn_interruption`` / ``classify_exception_interruption`` map every abnormal exit
  (stream failure, repetition guard, outer loop-error cap, max iterations, /stop, gateway
  restart, inactivity timeout, unhandled exception) onto ONE fixed Chinese sentence — never a
  traceback, never ``str(exc)``, never a provider payload.
* The turn's ONE live card is rewritten IN PLACE to the ``已中断`` terminal (status line +
  the one sentence); no second message is ever sent.
* ``TurnLiveCardController.close()`` JOINS the in-flight create first (the zombie-card race);
  when the create outlives the bounded join the terminal is PARKED and written by the create
  task itself once it lands — only a definitively failed create degrades to ONE plain text.
* No card at all (failed before the debounce, create refused) → exactly ONE plain text
  ``⚠️ 已中断：{reason}``; a refused or raising PATCH rewrite degrades the same way with a
  WARNING (PLAN §3.4 rows 7/8: the no-card lane stays a plain send, the refused/raising
  rewrite adds the WARNING).
* Normal completed turns keep the v3.6 final card (the answer alone); intentional silence
  keeps the quiet ``已结束`` close.

v1.1.1 port (phase 2 round 1): the feishu plugin lives in its own tree and is imported
here as the package ``feishu_plugin`` (``_load_feishu_plugin``); the card seams are
exercised through ``_FinalCardAdapter`` — the mixin composed exactly the way round 2's
one-line ``feishu/adapter.py`` base-list edit will compose it. The full-turn tests (the
runner-driven turns whose ``finally`` stamps the reason, and the ``base.py`` /
``session_ingress.py`` delivery-lane branches) return with that round-2 wiring; see
REPORT-phase2-r1.md.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import logging
import os
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Optional

import pytest

import gateway.run  # module level: collection-time import, before the home_io_guard installs
from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource

FINAL_TEXT = "这是最终答复：已完成。"
ACTIVITY = {"categories": {"terminal": 2, "web": 1}, "elapsed_seconds": 63.0}

# The exact one-sentence copy every abnormal terminal renders (and nothing else).
COPY_USER_STOP = "回合已被手动停止。"
COPY_GATEWAY_SHUTDOWN = "网关正在重启或关闭，回合已中断。"
COPY_INTERRUPTED = "回合已被中途打断。"
COPY_TIMEOUT = "回合执行超时，已自动中断。"
COPY_REPETITION = "模型输出触发循环保护，回合已中断。"
COPY_LOOP_ERROR = "执行过程中连续出错达到上限，回合已中断。"
COPY_MAX_TURNS = "已达到最大执行轮次上限，回合已中断。"
COPY_STREAM_FAILED = "模型流响应异常中止，回合已中断。"
COPY_RATE_LIMIT = "模型服务繁忙或触发限流，回合已中断。"
COPY_AUTH = "模型鉴权或额度不可用，回合已中断。"
COPY_CONTEXT = "上下文长度超出限制，回合已中断。"
COPY_CONTENT_POLICY = "请求或输出触发内容安全策略，回合已中断。"
COPY_GENERIC = "模型调用或执行发生异常，回合已中断。"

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
    from gateway.config import Platform as _Platform
    from gateway.platform_registry import PlatformEntry, platform_registry

    register = importlib.import_module(f"{package}.register")
    if not register.core_ships_feishu() and not platform_registry.is_registered("feishu"):
        platform_registry.register(PlatformEntry(source="plugin", **register.platform_kwargs()))
    # Mint the dynamic enum member: Platform("feishu") is what registration makes
    # resolvable, and the member attribute (Platform.FEISHU) only exists after the first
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
    """Transport double: records create/reply/patch; create/update outcomes switchable."""

    def __init__(self, *, create_outcome: str = "ok", update_outcome: str = "ok"):
        self.calls: list[dict] = []
        self.create_outcome = create_outcome
        self.update_outcome = update_outcome
        self._next_id = 1

    def _ok(self) -> SimpleNamespace:
        message_id = f"om_new_{self._next_id}"
        self._next_id += 1
        return SimpleNamespace(success=lambda: True, code=0, msg="ok",
                               data=SimpleNamespace(message_id=message_id, parent_id=None))

    @staticmethod
    def _rewrite_ok() -> SimpleNamespace:
        return SimpleNamespace(success=lambda: True, code=0, msg="ok",
                               data=SimpleNamespace(message_id="om_rewritten", parent_id=None))

    @staticmethod
    def _reject(msg: str = "invalid card content") -> SimpleNamespace:
        return SimpleNamespace(success=lambda: False, code=230001, msg=msg)

    def create(self, request) -> SimpleNamespace:
        self.calls.append({"api": "create", "request": request})
        if self.create_outcome == "raise":
            raise TimeoutError("network timeout")
        if (getattr(request.request_body, "msg_type", "") == "interactive"
                and self.create_outcome == "reject"):
            return self._reject()
        return self._ok()

    def reply(self, request) -> SimpleNamespace:
        self.calls.append({"api": "reply", "request": request})
        if self.create_outcome == "raise":
            raise TimeoutError("network timeout")
        if (getattr(request.request_body, "msg_type", "") == "interactive"
                and self.create_outcome == "reject"):
            return self._reject()
        return self._ok()

    def update(self, request) -> SimpleNamespace:
        self.calls.append({"api": "update", "request": request})
        return self._reject("invalid msg_type")

    def patch(self, request) -> SimpleNamespace:
        self.calls.append({"api": "patch", "request": request})
        if self.update_outcome == "raise":
            raise TimeoutError("network timeout")
        if self.update_outcome == "reject":
            return self._reject()
        return self._rewrite_ok()


def _feishu_adapter(*, create_outcome: str = "ok", update_outcome: str = "ok"):
    """A real (mixin-composed) FeishuAdapter with its lark client swapped for the
    recording transport."""
    adapter = _FinalCardAdapter(PlatformConfig(enabled=True, token="***"))
    api = _FakeMessageAPI(create_outcome=create_outcome, update_outcome=update_outcome)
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


def _stamped_event(reason: str, *, live_id: str = "om_live_7",
                   activity: Optional[dict] = None) -> MessageEvent:
    """A delivery event carrying an executed abnormal turn's stamps."""
    event = _event(activity or ACTIVITY)
    event._hermes_final_card_live_id = live_id
    event._hermes_final_card_interrupt_reason = reason
    return event


def _counts(api) -> dict[str, int]:
    return {kind: sum(1 for c in api.calls if c["api"] == kind)
            for kind in ("create", "reply", "update", "patch")}


def _text_payloads(api) -> list[str]:
    """The plain-text message bodies ever sent (the card lane is interactive/patch)."""
    out = []
    for call in api.calls:
        if call["api"] in ("create", "reply") and getattr(
                call["request"].request_body, "msg_type", None) == "text":
            out.append(json.loads(call["request"].request_body.content)["text"])
    return out


def _card_contents(api) -> list[str]:
    """Every card body content ever put on the wire (creates and rewrites)."""
    out = []
    for call in api.calls:
        body = call["request"].request_body
        if call["api"] == "patch" or getattr(body, "msg_type", None) == "interactive":
            out.append(json.loads(body.content)["body"]["elements"][0]["content"])
    return out


# ── the authoritative classifiers ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("result, expected", [
    # /stop and supersession
    ({"interrupted": True, "interrupt_message": "Stop requested"}, COPY_USER_STOP),
    ({"interrupted": True, "interrupt_message": "Gateway restarting"}, COPY_GATEWAY_SHUTDOWN),
    ({"interrupted": True, "interrupt_message": "Gateway shutting down"}, COPY_GATEWAY_SHUTDOWN),
    ({"interrupted": True, "interrupt_message": "Session ended while the turn was running"},
     COPY_INTERRUPTED),
    ({"interrupted": True}, COPY_INTERRUPTED),
    # budget / loop caps
    ({"turn_exit_reason": "max_iterations_reached(25/25)", "completed": False}, COPY_MAX_TURNS),
    ({"turn_exit_reason": "repeated_outer_errors(6)", "failure_reason": "loop_error",
      "failed": True}, COPY_LOOP_ERROR),
    ({"failure_reason": "loop_error", "failed": True}, COPY_LOOP_ERROR),
    ({"turn_exit_reason": "error_near_max_iterations(23)", "failed": True}, COPY_LOOP_ERROR),
    ({"turn_exit_reason": "pending_tool_result", "failed": True}, COPY_LOOP_ERROR),
    ({"failed": True, "completed": False, "failure_reason": "invalid_response",
      "error": "这条回复已停止：模型的正文陷入了循环"}, COPY_REPETITION),
    ({"partial": True, "error": "repetition detected"}, COPY_REPETITION),
    # inactivity timeout
    ({"failed": True, "failure_reason": "timeout"}, COPY_TIMEOUT),
    ({"interrupted": True, "interrupt_message": "Execution timed out (inactivity)"}, COPY_TIMEOUT),
    # provider verdicts
    ({"failed": True, "failure_reason": "invalid_response"}, COPY_STREAM_FAILED),
    ({"failed": True, "failure_reason": "truncated"}, COPY_STREAM_FAILED),
    ({"failed": True, "failure_reason": "empty_response"}, COPY_STREAM_FAILED),
    ({"failed": True, "failure_reason": "server_error"}, COPY_STREAM_FAILED),
    ({"failed": True, "failure_reason": "rate_limit"}, COPY_RATE_LIMIT),
    ({"failed": True, "failure_reason": "overloaded"}, COPY_RATE_LIMIT),
    ({"failed": True, "failure_reason": "auth"}, COPY_AUTH),
    ({"failed": True, "failure_reason": "billing"}, COPY_AUTH),
    ({"failed": True, "failure_reason": "model_entitlement"}, COPY_AUTH),
    ({"compression_exhausted": True, "failed": True}, COPY_CONTEXT),
    ({"failed": True, "failure_reason": "context_overflow"}, COPY_CONTEXT),
    ({"failed": True, "failure_reason": "content_policy_blocked"}, COPY_CONTENT_POLICY),
    ({"turn_exit_reason": "interpreter_shutdown", "failed": True}, COPY_GATEWAY_SHUTDOWN),
    # everything else abnormal
    ({"failed": True}, COPY_GENERIC),
    ({"partial": True}, COPY_GENERIC),
])
def test_classify_turn_interruption_table(result, expected):
    from gateway.run_turn_final_card import classify_turn_interruption

    assert classify_turn_interruption(result) == expected


@pytest.mark.parametrize("result", [
    {"final_response": FINAL_TEXT, "messages": [], "api_calls": 2, "completed": True},
    {"final_response": "[SILENT]", "messages": [], "api_calls": 2, "completed": True},
    {"final_response": "", "messages": [], "api_calls": 0, "completed": True},
    None,
])
def test_classifier_normal_and_silent_turns_return_none(result):
    """Invariant 1: a normal (or intentionally silent) turn never hits the classifier."""
    from gateway.run_turn_final_card import classify_turn_interruption

    assert classify_turn_interruption(result) is None


def test_classifier_stale_superseded_maps_to_user_stop():
    from gateway.run_turn_final_card import classify_turn_interruption

    assert classify_turn_interruption(None, stale_superseded=True) == COPY_USER_STOP


def test_classifier_copy_never_embeds_raw_payload():
    """The returned sentence is one of the fixed strings — raw provider text, exception
    bodies and tracebacks never ride along (info-leakage guard)."""
    from gateway.run_turn_final_card import classify_turn_interruption

    for result in (
        {"failed": True, "error": "RuntimeError('boom')\nTraceback (most recent call last): …"},
        {"failed": True, "final_response": "Authorization failed for key sk-abc123"},
        {"interrupted": True, "interrupt_message": "Stop requested by user_id=42 token=zzz"},
    ):
        reason = classify_turn_interruption(result)
        assert isinstance(reason, str) and reason
        for banned in ("boom", "Traceback", "RuntimeError", "sk-abc123", "token=zzz", "user_id"):
            assert banned not in reason, f"raw payload leaked into the interrupt copy: {reason}"


def _exc_with_status(code: int) -> Exception:
    exc = RuntimeError(f"http {code}")
    exc.status_code = code  # type: ignore[attr-defined]
    return exc


@pytest.mark.parametrize("exc, expected", [
    (asyncio.CancelledError(), COPY_INTERRUPTED),
    (TimeoutError("read timed out"), COPY_TIMEOUT),
    (_exc_with_status(401), COPY_AUTH),
    (_exc_with_status(403), COPY_AUTH),
    (_exc_with_status(429), COPY_RATE_LIMIT),
    (_exc_with_status(503), COPY_STREAM_FAILED),
    (_exc_with_status(500), COPY_STREAM_FAILED),
    (RuntimeError("boom\nTraceback (most recent call last):"), COPY_GENERIC),
])
def test_classify_exception_interruption_table(exc, expected):
    from gateway.run_turn_final_card import classify_exception_interruption

    assert classify_exception_interruption(exc) == expected


def test_classify_exception_launch_credentials_maps_to_auth():
    from gateway.run_turn_final_card import classify_exception_interruption

    exc = RuntimeError("route key changed")
    exc.reason = "launch_credentials_unavailable"  # type: ignore[attr-defined]
    assert classify_exception_interruption(exc) == COPY_AUTH


def test_classify_exception_copy_never_embeds_str_exc():
    from gateway.run_turn_final_card import classify_exception_interruption

    reason = classify_exception_interruption(RuntimeError("secret detail sk-live-999"))
    assert reason == COPY_GENERIC
    assert "secret" not in reason and "sk-live-999" not in reason


def test_stamp_final_card_activity_stamps_reason_and_attach_moves_it():
    """The gateway's own stamp/attach pair carries the reason beside the live id."""
    from gateway.run_turn_final_card import attach_event_activity, stamp_final_card_activity

    response = {"failed": True, "final_response": "", "messages": [], "api_calls": 3}
    stamp_final_card_activity(response, SimpleNamespace(final_card_recorder=None,
                                                        final_card_live=None))
    assert response["_turn_final_card_interrupt_reason"] == COPY_GENERIC

    event = _event()
    attach_event_activity(event, response)
    assert event._hermes_final_card_interrupt_reason == COPY_GENERIC
    assert "_turn_final_card_interrupt_reason" not in response


@pytest.mark.asyncio
async def test_close_final_card_live_forwards_interrupt_reason():
    from gateway.run_turn_final_card import close_final_card_live

    seen: list[Optional[str]] = []

    class _FakeLive:
        async def close(self, *, interrupt_reason=None):
            seen.append(interrupt_reason)

    await close_final_card_live(SimpleNamespace(final_card_live=_FakeLive()),
                                interrupt_reason=COPY_TIMEOUT)
    assert seen == [COPY_TIMEOUT]
    # Default stays the quiet close (已结束), and a stamp-less ctx is a no-op.
    await close_final_card_live(SimpleNamespace(final_card_live=_FakeLive()))
    await close_final_card_live(SimpleNamespace())
    assert seen == [COPY_TIMEOUT, None]


# ── the terminal card layout ──────────────────────────────────────────────────────────────


def test_build_interrupted_card_shape():
    from feishu_plugin.final_only_card import build_interrupted_card

    card = build_interrupted_card(COPY_USER_STOP, ACTIVITY)
    assert card["schema"] == "2.0"
    content = card["body"]["elements"][0]["content"]
    assert content.split("\n")[0] == f"已中断 · {compact(63)}"
    assert COPY_USER_STOP in content
    assert card["config"]["summary"]["content"] == f"已中断：{COPY_USER_STOP}"


def compact(seconds: float) -> str:
    secs = int(seconds)
    return f"{secs // 60} 分 {secs % 60} 秒" if secs >= 60 else f"{secs} 秒"


def test_build_interrupted_card_without_activity_renders_bare_status():
    from feishu_plugin.final_only_card import build_interrupted_card

    card = build_interrupted_card(COPY_STREAM_FAILED, None)
    content = card["body"]["elements"][0]["content"]
    assert content.split("\n")[0] == "已中断"
    assert COPY_STREAM_FAILED in content


def test_sanitize_interrupt_reason_bounds_and_neutralizes():
    from feishu_plugin.final_only_card import _sanitize_interrupt_reason

    # Newlines/tabs collapse; backticks (markdown escapes) are stripped.
    assert _sanitize_interrupt_reason("回合\n被\t打断。`x`") == "回合 被 打断。x"
    # Over-long input is bounded, single line.
    bounded = _sanitize_interrupt_reason("错" * 500)
    assert len(bounded) == 200 and bounded.endswith("…") and "\n" not in bounded
    # Empty degrades to the fixed sentence, never an empty card line.
    assert _sanitize_interrupt_reason(None) == "回合异常结束，已中断。"
    assert _sanitize_interrupt_reason("") == "回合异常结束，已中断。"


# ── controller: the in-flight create race and the parked terminal ────────────────────────


def _controller(adapter, **kwargs):
    from gateway.run_turn_final_card import TurnFinalCardRecorder, TurnLiveCardController

    return TurnLiveCardController(
        adapter=adapter, chat_id="oc_1", reply_to=None, metadata=None,
        recorder=TurnFinalCardRecorder(), still_current=lambda: True,
        schedule=lambda coro: asyncio.ensure_future(coro),
        create_delay=kwargs.get("create_delay", 0.0), interval=kwargs.get("interval", 0.05))


async def _wait_for_card(controller, timeout: float = 5.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if controller.message_id:
            return controller.message_id
        await asyncio.sleep(0.01)
    raise AssertionError("the live card was never created")


@pytest.mark.asyncio
async def test_close_waits_for_inflight_create_then_rewrites_interrupted(monkeypatch):
    """更正 1 (the production race): the create's HTTP is on the wire when the turn fails.
    ``close(interrupt_reason=...)`` must JOIN it, then rewrite THAT card to 已中断 — one
    message total, no plain text, no zombie 正在处理."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()
    entered, release = asyncio.Event(), asyncio.Event()
    real_create = adapter.create_live_progress_card

    async def blocked_create(**kwargs):
        entered.set()
        await release.wait()  # the HTTP is slow: the turn ends while it is in flight
        return await real_create(**kwargs)

    adapter.create_live_progress_card = blocked_create
    controller = _controller(adapter)

    await controller._kick()
    await asyncio.wait_for(entered.wait(), 5)

    closing = asyncio.create_task(controller.close(interrupt_reason=COPY_GENERIC))
    await asyncio.sleep(0.15)  # health: allow HX013 -- the delay IS the behaviour under test: close() must still be pending while the create HTTP is on the wire
    assert not closing.done(), \
        "close() returned while the create was still on the wire — the zombie-card race"
    release.set()
    await asyncio.wait_for(closing, 5)

    assert controller.message_id == "om_new_1"
    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, "exactly ONE card message exists"
    assert sent["patch"] == 1, "the terminal is ONE in-place rewrite of that card"
    assert _text_payloads(api) == [], "no plain-text fallback was ever sent"
    assert "已中断" in api.calls[-1]["request"].request_body.content
    assert COPY_GENERIC in api.calls[-1]["request"].request_body.content
    assert "正在处理" not in api.calls[-1]["request"].request_body.content


@pytest.mark.asyncio
async def test_close_timeout_parks_terminal_then_card_lands_interrupted(monkeypatch):
    """更正 2: the create outlives the bounded join. close() must NOT send a plain text now
    (that would leave a 正在处理 card + a text — two messages); the create task itself
    rewrites the card to 已中断 once it lands. Total messages: 1."""
    from gateway import run_turn_final_card
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_JOIN_TIMEOUT_S", 0.15)
    adapter, api = _feishu_adapter()
    entered, release = asyncio.Event(), asyncio.Event()
    real_create = adapter.create_live_progress_card

    async def blocked_create(**kwargs):
        entered.set()
        await release.wait()
        return await real_create(**kwargs)

    adapter.create_live_progress_card = blocked_create
    controller = _controller(adapter)

    await controller._kick()
    await asyncio.wait_for(entered.wait(), 5)

    closing = asyncio.create_task(controller.close(interrupt_reason=COPY_TIMEOUT))
    await asyncio.wait_for(closing, 1.0)  # returns after the bounded join, no text sent
    assert _text_payloads(api) == [], "close() must not fire a fallback text while parked"
    assert _counts(api)["patch"] == 0, "nothing was rewritten while the create was parked"

    release.set()  # the Feishu answer arrives AFTER close() already returned
    await asyncio.wait_for(controller._inflight, 5)
    for _ in range(100):  # the parked terminal lands right after the create
        if _counts(api)["patch"] == 1:
            break
        await asyncio.sleep(0.01)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, "still exactly ONE card message"
    assert sent["patch"] == 1, "the parked terminal rewrote the landed card in place"
    assert _text_payloads(api) == []
    content = api.calls[-1]["request"].request_body.content
    assert "已中断" in content and COPY_TIMEOUT in content
    assert "正在处理" not in content


@pytest.mark.asyncio
async def test_close_timeout_parked_create_fails_one_plain_text(monkeypatch):
    """更正 2 fallback: the parked create comes back definitively FAILED — the controller
    degrades to exactly ONE plain text ``⚠️ 已中断：…`` (PLAN §3.4 row 7: the no-card lane
    is the plain send; the WARNING belongs to the refused/raising PATCH rewrite, row 8)."""
    from gateway import run_turn_final_card
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_JOIN_TIMEOUT_S", 0.15)
    adapter, api = _feishu_adapter()
    entered, release = asyncio.Event(), asyncio.Event()

    async def failing_create(**kwargs):
        entered.set()
        await release.wait()
        raise TimeoutError("network timeout")  # a definitive create failure

    adapter.create_live_progress_card = failing_create
    controller = _controller(adapter)

    await controller._kick()
    await asyncio.wait_for(entered.wait(), 5)

    closing = asyncio.create_task(controller.close(interrupt_reason=COPY_GENERIC))
    await asyncio.wait_for(closing, 1.0)
    release.set()
    await asyncio.wait_for(controller._inflight, 5)
    for _ in range(100):
        if _text_payloads(api):
            break
        await asyncio.sleep(0.01)

    texts = _text_payloads(api)
    assert texts == [f"⚠️ 已中断：{COPY_GENERIC}"], "exactly ONE plain-text interrupt notice"
    assert _counts(api)["patch"] == 0, "no card existed, nothing was rewritten"
    assert _counts(api)["create"] + _counts(api)["reply"] == 1, "no message beside the notice"


@pytest.mark.asyncio
async def test_close_without_card_falls_back_to_one_plain_text(monkeypatch):
    """A turn that fails before the create debounce (no card was ever minted): the terminal
    degrades to exactly ONE plain text, never silence."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()
    controller = _controller(adapter)  # never kicked: no card exists

    await controller.close(interrupt_reason=COPY_STREAM_FAILED)

    assert _text_payloads(api) == [f"⚠️ 已中断：{COPY_STREAM_FAILED}"]
    assert _counts(api)["create"] + _counts(api)["reply"] == 1
    assert _counts(api)["patch"] == 0


@pytest.mark.asyncio
async def test_close_without_reason_writes_the_quiet_closed_status(monkeypatch):
    """The reason-less close keeps its old quiet behaviour: 已结束, no reason line, no text."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()
    controller = _controller(adapter)

    await controller._kick()
    await _wait_for_card(controller)
    await controller.close()

    contents = _card_contents(api)
    assert contents and "已结束" in contents[-1]
    assert "已中断" not in contents[-1]
    assert _text_payloads(api) == []


# ── the interrupted final send: refused / raising PATCH rewrite degrades to ONE text ──────


@pytest.mark.asyncio
async def test_interrupted_patch_rejected_warns_and_one_plain_text(monkeypatch, caplog):
    """The final rewrite is definitively refused by Feishu: WARNING + exactly ONE plain
    text ⚠️ 已中断 (never a second card, never silence)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter(update_outcome="reject")
    event = _stamped_event(COPY_RATE_LIMIT)

    with caplog.at_level(logging.WARNING, logger="feishu_plugin.final_only_card"):
        result, _ = await adapter.send_final_ledgered(event, "k", FINAL_TEXT, {})

    assert result.success is True
    assert [c["api"] for c in api.calls] == ["patch", "create"]
    texts = _text_payloads(api)
    assert texts == [f"⚠️ 已中断：{COPY_RATE_LIMIT}"]
    assert any("interrupted PATCH rejected" in r.message for r in caplog.records
               if r.levelname == "WARNING")


@pytest.mark.asyncio
async def test_interrupted_patch_raise_warns_and_one_plain_text(monkeypatch, caplog):
    """The final rewrite RAISES (ambiguous transport): the exception is caught, a WARNING
    is logged, and exactly ONE plain text goes out."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter(update_outcome="raise")
    event = _stamped_event(COPY_AUTH)

    with caplog.at_level(logging.WARNING, logger="feishu_plugin.final_only_card"):
        result, _ = await adapter.send_final_ledgered(event, "k", FINAL_TEXT, {})

    assert result.success is True
    assert [c["api"] for c in api.calls] == ["patch", "create"]
    texts = _text_payloads(api)
    assert texts == [f"⚠️ 已中断：{COPY_AUTH}"]
    assert any("interrupted PATCH raised" in r.message for r in caplog.records
               if r.levelname == "WARNING")


# ── full turns through the real gateway chain (fake agent + fake transport) ───────────────


def _install_fake_agent(monkeypatch, agent_cls):
    fake_run_agent = ModuleType("run_agent")
    fake_run_agent.AIAgent = agent_cls
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)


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


def _tighten_cadence(monkeypatch, *, create_delay: float = 0.05, interval: float = 0.15):
    from gateway import run_turn_final_card
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_CREATE_DELAY_S", create_delay)
    monkeypatch.setattr(run_turn_final_card, "_LIVE_CARD_UPDATE_INTERVAL_S", interval)


async def _run_turn(runner, *, message: str = "hello", chat_id: str = "oc_1",
                    session: str = "feishu-1"):
    source = SessionSource(
        platform=FEISHU_PLATFORM, chat_id=chat_id, chat_type="p2p", thread_id=None, user_id="ou_user",
    )
    return await runner._run_agent(
        message=message, context_prompt="", history=[], source=source,
        session_id=session, session_key=f"agent:main:feishu:dm:{chat_id}:{session}",
        event_message_id="om_trigger_1",
    )


class _ToolUsingAgent:
    """Fires one tool event (mints the live card), waits, then returns the class's result."""

    result: dict = {"final_response": FINAL_TEXT, "messages": [], "api_calls": 2, "completed": True}

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb:
            cb("tool.started", "terminal", "ls -la", {})
            time.sleep(0.25)  # health: allow HX013 -- the delay IS the behaviour under test: long enough to mint the live card
        return dict(type(self).result)


class _ExplodingAgent(_ToolUsingAgent):
    """Mints the live card, then the agent thread raises: the turn exits abnormally."""

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        if cb:
            cb("tool.started", "terminal", "ls -la", {})
            time.sleep(0.25)  # health: allow HX013 -- the delay IS the behaviour under test: the card must be minted before the explosion
        raise RuntimeError("agent exploded: secret detail sk-live-999")


def _failed_agent(result: dict) -> type:
    return type(f"_Agent_{abs(hash(json.dumps(result, sort_keys=True)))%10000}",
                (_ToolUsingAgent,), {"result": result})


def _turn_env(monkeypatch, tmp_path, agent_cls, adapter):
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    _install_fake_agent(monkeypatch, agent_cls)
    _tighten_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})
    return _make_runner(adapter)


async def _deliver(adapter, result, *, text: str) -> tuple:
    """Mirror the completion lane: move the result's stamps onto a real event, send the
    final through the one ledgered choke point."""
    from gateway.run_turn_final_card import attach_event_activity

    event = _event()
    attach_event_activity(event, result)
    send_result, _used = await adapter.send_final_ledgered(
        event, "agent:main:feishu:dm:oc_1", text, {})
    return event, send_result


async def _assert_interrupted_card(api, *, reason: str):
    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, \
        f"exactly ONE card message — the terminal is a rewrite, got {api.calls}"
    assert _text_payloads(api) == [], "no plain-text fallback ever fired (the card exists)"
    contents = _card_contents(api)
    assert contents, "the card was never rewritten"
    terminal = contents[-1]
    assert "已中断" in terminal, f"the terminal card must say 已中断, got: {terminal!r}"
    assert reason in terminal
    assert "正在处理" not in terminal
    for banned in ("boom", "Traceback", "RuntimeError", "sk-live-999", "secret"):
        assert banned not in terminal, f"raw failure payload leaked onto the card: {terminal!r}"


@pytest.mark.asyncio
async def test_inflight_create_race_full_turn_never_leaves_zombie(monkeypatch, tmp_path):
    """更正 1 through the REAL turn chain: the create hangs past the agent's failure; the
    cleanup's close() joins it, then rewrites that card to 已中断. One message, no text,
    no zombie 正在处理 card."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    _install_fake_agent(monkeypatch, _ExplodingAgent)
    _tighten_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})
    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)
    real_create = adapter.create_live_progress_card

    async def slow_create(**kwargs):
        await asyncio.sleep(0.6)  # health: allow HX013 -- the delay IS the behaviour under test: lands well after the turn failed (~0.3s), inside the join
        return await real_create(**kwargs)

    adapter.create_live_progress_card = slow_create

    with pytest.raises(RuntimeError, match="agent exploded"):
        await _run_turn(runner)

    await _assert_interrupted_card(api, reason=COPY_GENERIC)


@pytest.mark.asyncio
async def test_exception_turn_rewrites_live_card_to_interrupted(monkeypatch, tmp_path):
    """An unhandled agent exception after the card was minted: the same card is rewritten
    to 已中断, and the exception text never reaches the card."""
    adapter, api = _feishu_adapter()
    runner = _turn_env(monkeypatch, tmp_path, _ExplodingAgent, adapter)

    with pytest.raises(RuntimeError, match="agent exploded"):
        await _run_turn(runner)

    await _assert_interrupted_card(api, reason=COPY_GENERIC)


@pytest.mark.asyncio
async def test_create_failed_exception_turn_sends_one_plain_text(monkeypatch, tmp_path):
    """The create was definitively refused (no card exists): the abnormal turn degrades to
    exactly ONE plain-text interrupt notice + a WARNING, never silence."""
    adapter, api = _feishu_adapter(create_outcome="reject")
    runner = _turn_env(monkeypatch, tmp_path, _ExplodingAgent, adapter)

    with pytest.raises(RuntimeError, match="agent exploded"):
        await _run_turn(runner)

    texts = _text_payloads(api)
    assert texts == [f"⚠️ 已中断：{COPY_GENERIC}"]
    assert _counts(api)["patch"] == 0
    interactive = [c for c in api.calls if getattr(c["request"].request_body, "msg_type", None)
                   == "interactive"]
    assert len(interactive) == 1, "the refused create attempt, never a minted card"


@pytest.mark.asyncio
async def test_failed_stream_result_rewrites_card(monkeypatch, tmp_path):
    agent = _failed_agent({"final_response": "⚠️ 回复异常中止", "messages": [], "api_calls": 2,
                           "completed": False, "failed": True, "failure_reason": "invalid_response"})
    adapter, api = _feishu_adapter()
    runner = _turn_env(monkeypatch, tmp_path, agent, adapter)

    result = await _run_turn(runner)
    assert result.get("_turn_final_card_interrupt_reason") == COPY_STREAM_FAILED

    _event_obj, send_result = await _deliver(adapter, result, text="⚠️ 回复异常中止")
    assert send_result.success is True
    await _assert_interrupted_card(api, reason=COPY_STREAM_FAILED)


@pytest.mark.asyncio
async def test_repetition_loop_result_rewrites_card(monkeypatch, tmp_path):
    agent = _failed_agent({"final_response": "", "messages": [], "api_calls": 2,
                           "completed": False, "failed": True, "failure_reason": "invalid_response",
                           "error": "这条回复已停止：模型的正文陷入了循环"})
    adapter, api = _feishu_adapter()
    runner = _turn_env(monkeypatch, tmp_path, agent, adapter)

    result = await _run_turn(runner)
    assert result.get("_turn_final_card_interrupt_reason") == COPY_REPETITION

    _event_obj, send_result = await _deliver(adapter, result, text="模型正文循环")
    assert send_result.success is True
    await _assert_interrupted_card(api, reason=COPY_REPETITION)


@pytest.mark.asyncio
async def test_max_iterations_result_rewrites_card(monkeypatch, tmp_path):
    agent = _failed_agent({"final_response": "阶段总结…", "messages": [], "api_calls": 25,
                           "completed": False, "turn_exit_reason": "max_iterations_reached(25/25)"})
    adapter, api = _feishu_adapter()
    runner = _turn_env(monkeypatch, tmp_path, agent, adapter)

    result = await _run_turn(runner)
    assert result.get("_turn_final_card_interrupt_reason") == COPY_MAX_TURNS

    _event_obj, send_result = await _deliver(adapter, result, text="阶段总结…")
    assert send_result.success is True
    await _assert_interrupted_card(api, reason=COPY_MAX_TURNS)


@pytest.mark.asyncio
async def test_timeout_failure_result_rewrites_card(monkeypatch, tmp_path):
    agent = _failed_agent({"final_response": "执行超时诊断行", "messages": [], "api_calls": 3,
                           "completed": False, "failed": True, "failure_reason": "timeout"})
    adapter, api = _feishu_adapter()
    runner = _turn_env(monkeypatch, tmp_path, agent, adapter)

    result = await _run_turn(runner)
    assert result.get("_turn_final_card_interrupt_reason") == COPY_TIMEOUT

    _event_obj, send_result = await _deliver(adapter, result, text="执行超时诊断行")
    assert send_result.success is True
    await _assert_interrupted_card(api, reason=COPY_TIMEOUT)


@pytest.mark.asyncio
async def test_loop_error_result_rewrites_card(monkeypatch, tmp_path):
    agent = _failed_agent({"final_response": "", "messages": [], "api_calls": 6,
                           "completed": False, "failed": True, "failure_reason": "loop_error",
                           "turn_exit_reason": "repeated_outer_errors(6)"})
    adapter, api = _feishu_adapter()
    runner = _turn_env(monkeypatch, tmp_path, agent, adapter)

    result = await _run_turn(runner)
    assert result.get("_turn_final_card_interrupt_reason") == COPY_LOOP_ERROR

    _event_obj, send_result = await _deliver(adapter, result, text="连续出错")
    assert send_result.success is True
    await _assert_interrupted_card(api, reason=COPY_LOOP_ERROR)


@pytest.mark.asyncio
async def test_user_stop_result_stamps_the_manual_stop_copy(monkeypatch, tmp_path):
    agent = _failed_agent({"final_response": "", "messages": [], "api_calls": 3,
                           "completed": False, "interrupted": True,
                           "interrupt_message": "Stop requested"})
    adapter, api = _feishu_adapter()
    runner = _turn_env(monkeypatch, tmp_path, agent, adapter)

    result = await _run_turn(runner)
    assert result.get("_turn_final_card_interrupt_reason") == COPY_USER_STOP
    assert result.get("_turn_final_card_live_id"), "the /stop'd turn still owns its live card"


@pytest.mark.asyncio
async def test_normal_completed_turn_final_card_is_the_answer(monkeypatch, tmp_path):
    """更正 3: a normal turn's final card stays the answer itself — no 已中断, no counts."""
    adapter, api = _feishu_adapter()
    runner = _turn_env(monkeypatch, tmp_path, _ToolUsingAgent, adapter)

    result = await _run_turn(runner)
    assert not result.get("_turn_final_card_interrupt_reason")

    _event_obj, send_result = await _deliver(adapter, result, text=FINAL_TEXT)
    assert send_result.success is True
    contents = _card_contents(api)
    assert contents[-1] == FINAL_TEXT, "the final card is the answer alone"
    assert "已中断" not in contents[-1]
    assert _text_payloads(api) == []


@pytest.mark.asyncio
async def test_user_stop_empty_response_lane_rewrites_interrupted(monkeypatch):
    """A /stop'd turn reaches delivery with an EMPTY response: the adapter lifecycle's
    no-text branch rewrites the live card to 已中断 · 手动停止 (the old code closed it to
    the reason-less 已结束 or left it mid-turn)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    async def silent_handler(event):
        return None  # /stop: nothing left to say

    adapter.set_message_handler(silent_handler)
    event = _stamped_event(COPY_USER_STOP)
    session_key = "agent:main:feishu:dm:oc_chat:stop1"

    await asyncio.wait_for(adapter._process_message_background(event, session_key), 10)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 0, "no new message: the card is rewritten in place"
    assert sent["patch"] == 1
    content = _card_contents(api)[0]
    assert "已中断" in content and COPY_USER_STOP in content
    assert "已结束" not in content
    assert api.calls[0]["request"].message_id == "om_live_7"


@pytest.mark.asyncio
async def test_normal_silent_turn_close_stays_the_quiet_status(monkeypatch):
    """更正 3 / invariant 1: an intentionally silent turn WITHOUT an interrupt reason keeps
    the original 已结束 close — the classifier never fires for healthy silence."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    async def silent_handler(event):
        return None

    adapter.set_message_handler(silent_handler)
    event = _event(ACTIVITY)
    event._hermes_final_card_live_id = "om_live_9"
    session_key = "agent:main:feishu:dm:oc_chat:sl2"

    await asyncio.wait_for(adapter._process_message_background(event, session_key), 10)

    sent = _counts(api)
    assert sent["patch"] == 1 and sent["create"] + sent["reply"] == 0
    content = _card_contents(api)[0]
    assert "已结束" in content and "已中断" not in content


@pytest.mark.asyncio
async def test_settle_deliver_response_empty_rewrites_interrupted(monkeypatch):
    """The settle lane (session_ingress.deliver_response) with an empty reply: the stamps
    still close the turn's card to 已中断 — the old code returned before ever touching it."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    from gateway.session_ingress import deliver_response

    adapter, api = _feishu_adapter()
    event = _stamped_event(COPY_STREAM_FAILED)

    delivered = await asyncio.wait_for(
        deliver_response(adapter, event, "agent:main:feishu:dm:oc_chat:st1", ""), 10)

    assert delivered is True
    sent = _counts(api)
    assert sent["patch"] == 1 and sent["create"] + sent["reply"] == 0
    content = _card_contents(api)[0]
    assert "已中断" in content and COPY_STREAM_FAILED in content


@pytest.mark.asyncio
async def test_settle_deliver_response_nonempty_failed_rewrites_interrupted(monkeypatch):
    """The settle lane with a non-empty FAILED reply: send_final_ledgered's interrupt branch
    replaces the failure text with the ONE 已中断 card — never two messages."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    from gateway.session_ingress import deliver_response

    adapter, api = _feishu_adapter()
    event = _stamped_event(COPY_LOOP_ERROR, live_id="om_live_5")

    delivered = await asyncio.wait_for(
        deliver_response(adapter, event, "agent:main:feishu:dm:oc_chat:st2",
                         "抱歉，我暂时无法完成这个回复。"), 10)

    assert delivered is True
    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 0, "no new message: the card is rewritten"
    assert sent["patch"] >= 1
    content = _card_contents(api)[-1]
    assert "已中断" in content and COPY_LOOP_ERROR in content
    assert "抱歉" not in content, "the failure text is replaced, not duplicated"


@pytest.mark.asyncio
async def test_process_background_handler_exception_one_interrupted_card(monkeypatch, caplog):
    """base.py's BaseException branch: the live card is rewritten to 已中断 and the second
    error-notice message is suppressed (exactly one message in the chat)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    async def exploding_handler(event):
        raise RuntimeError("secret handler failure")

    adapter.set_message_handler(exploding_handler)
    event = _stamped_event(COPY_GENERIC)
    session_key = "agent:main:feishu:dm:oc_chat:ex1"

    await asyncio.wait_for(adapter._process_message_background(event, session_key), 10)

    sent = _counts(api)
    assert sent["patch"] == 1, "the interrupted card rewrite"
    assert sent["create"] + sent["reply"] == 0, \
        "no _notify_turn_error second message once the card lane delivered"
    content = _card_contents(api)[0]
    assert "已中断" in content and COPY_GENERIC in content
    assert "secret" not in content


@pytest.mark.asyncio
async def test_process_background_cancelled_rewrites_interrupted(monkeypatch):
    """base.py's CancelledError branch: a cancelled turn rewrites its card to 已中断
    (the production 12-30 12:07 shape: cancellation used to leave the zombie card)."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    async def cancelled_handler(event):
        raise asyncio.CancelledError()

    adapter.set_message_handler(cancelled_handler)
    event = _stamped_event(COPY_INTERRUPTED)
    session_key = "agent:main:feishu:dm:oc_chat:ca1"

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(adapter._process_message_background(event, session_key), 10)

    sent = _counts(api)
    assert sent["patch"] == 1 and sent["create"] + sent["reply"] == 0
    content = _card_contents(api)[0]
    assert "已中断" in content and COPY_INTERRUPTED in content


async def _run_main_handler_exception_turn(monkeypatch, tmp_path, agent_cls) -> tuple:
    """Drive the REAL chain end to end: adapter background processing -> the gateway's own
    message handler -> ``_handle_message_with_agent`` -> the REAL ``_run_agent`` turn whose
    agent explodes after minting the live card. The turn's cleanup hands the live-card
    terminal to the outer except branch, which must stamp the event; the event's own
    delivery then writes the terminal. Only turn preparation (session resolve/prepare) and
    hooks are stand-ins — the except handoff, the live-card controller, the error reply and
    every delivery lane are production code. Returns the fake transport for assertions."""
    from datetime import datetime
    from unittest.mock import AsyncMock, MagicMock

    from gateway.session import SessionEntry

    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    _install_fake_agent(monkeypatch, agent_cls)
    _tighten_cadence(monkeypatch)
    monkeypatch.setattr(gateway.run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway.run, "_resolve_runtime_agent_kwargs", lambda *a, **k: {"api_key": "***"})
    adapter, api = _feishu_adapter()
    runner = _make_runner(adapter)
    # emit: _handle_message_with_agent's agent:start hook; loaded_hooks=False: the turn
    # runner's callback wiring reads it (no hooks loaded -> no step callback).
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
        persistence_session_id="mh", persistence_owner="owner-mh",
    )
    runner._hmwa_resolve_session = AsyncMock(
        return_value=(source, session_entry, session_entry.session_key))
    runner._hmwa_prepare_turn = AsyncMock(return_value=(prepared, None))

    async def _gateway_handler(event):
        return await runner._handle_message_with_agent(
            event, source, session_entry.session_key, 1)

    adapter.set_message_handler(_gateway_handler)
    event = _event(message_id="om_in_mh")
    await asyncio.wait_for(
        adapter._process_message_background(event, session_entry.session_key), 15)
    return api


def _terminal_patch(api):
    """The LAST patch call: the turn's terminal rewrite (refresh-loop patches land earlier)."""
    patches = [c for c in api.calls if c["api"] == "patch"]
    assert patches, "the live card was never rewritten to a terminal"
    request = patches[-1]["request"]
    content = json.loads(request.request_body.content)["body"]["elements"][0]["content"]
    return request, content


@pytest.mark.asyncio
async def test_main_handler_exception_reason_reaches_delivery_as_interrupted_card(
        monkeypatch, tmp_path):
    """run_turn.py's except handoff, reason field: the REAL chain — an agent turn explodes
    after minting the live card; the except branch must put the classified interrupt reason
    on the event so the event's own delivery rewrites the card to 已中断 (one message, no
    raw exception body anywhere on the wire)."""
    api = await _run_main_handler_exception_turn(monkeypatch, tmp_path, _ExplodingAgent)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, \
        "the ONE live card the turn minted; no message after it"
    assert _text_payloads(api) == [], "no plain text beside the card"
    _request, content = _terminal_patch(api)
    assert "已中断" in content and COPY_GENERIC in content, \
        f"the turn's reason must reach the terminal, got: {content!r}"
    assert "正在处理" not in content
    for banned in ("boom", "Traceback", "RuntimeError", "sk-live-999", "secret"):
        assert banned not in content, f"raw failure payload leaked onto the card: {content!r}"


@pytest.mark.asyncio
async def test_main_handler_exception_live_id_handoff_keeps_terminal_a_rewrite(
        monkeypatch, tmp_path):
    """run_turn.py's except handoff, live-id field: the card id must ride the event too —
    the terminal is a PATCH of the card the turn minted (om_new_1), never a second plain
    text message beside a mid-turn zombie."""
    api = await _run_main_handler_exception_turn(monkeypatch, tmp_path, _ExplodingAgent)

    sent = _counts(api)
    assert sent["create"] + sent["reply"] == 1, \
        "exactly the turn's one card — the terminal never mints a second message"
    assert _text_payloads(api) == [], \
        "a lost live-id handoff degrades to a plain text next to the zombie card"
    request, content = _terminal_patch(api)
    assert "已中断" in content
    # om_new_1: the id the fake transport minted for the turn's own create — the rewrite must
    # target THAT card, proving the id came back through the handoff.
    assert request.message_id == "om_new_1", \
        f"the terminal must rewrite the turn's card, got {request.message_id!r}"


@pytest.mark.asyncio
async def test_main_handler_cancelled_branch_classifies_and_rewrites_interrupted(monkeypatch):
    """base.py's CancelledError branch (the 12-30 12:07 production shape): the turn already
    left its card (the handoff put the live id on the event, NO reason yet); the branch
    itself must classify the cancellation and rewrite that card to 已中断 before re-raising."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    async def cancelled_handler(event):
        raise asyncio.CancelledError()

    adapter.set_message_handler(cancelled_handler)
    event = _event(ACTIVITY, message_id="om_in_ca2")
    event._hermes_final_card_live_id = "om_live_ca2"  # the handoff brought the id back
    session_key = "agent:main:feishu:dm:oc_chat:ca2"

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(adapter._process_message_background(event, session_key), 10)

    sent = _counts(api)
    assert sent["patch"] == 1 and sent["create"] + sent["reply"] == 0, \
        "the branch's own rewrite is the one message"
    assert _text_payloads(api) == []
    content = _card_contents(api)[0]
    assert "已中断" in content and COPY_INTERRUPTED in content, \
        f"the branch must classify the cancellation, got: {content!r}"
    assert api.calls[0]["request"].message_id == "om_live_ca2"


@pytest.mark.asyncio
async def test_main_handler_exception_branch_classifies_and_suppresses_second_message(
        monkeypatch):
    """base.py's generic BaseException branch: same shape — the live id is on the event but
    the reason is NOT (the branch must classify it), and once the card lane delivered, the
    separate error-notice message stays silent: exactly one message in the chat."""
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    adapter, api = _feishu_adapter()

    async def exploding_handler(event):
        raise RuntimeError("secret handler failure sk-live-777")

    adapter.set_message_handler(exploding_handler)
    event = _event(ACTIVITY, message_id="om_in_ex2")
    event._hermes_final_card_live_id = "om_live_ex2"  # the handoff brought the id back
    session_key = "agent:main:feishu:dm:oc_chat:ex2"

    await asyncio.wait_for(adapter._process_message_background(event, session_key), 10)

    sent = _counts(api)
    assert sent["patch"] == 1, "the branch's own interrupted rewrite"
    assert sent["create"] + sent["reply"] == 0, \
        "_notify_turn_error stays silent once the card lane delivered — never two messages"
    assert _text_payloads(api) == []
    content = _card_contents(api)[0]
    assert "已中断" in content and COPY_GENERIC in content, \
        f"the branch must classify the exception, got: {content!r}"
    for banned in ("secret", "sk-live-777", "RuntimeError", "Traceback"):
        assert banned not in content
    assert api.calls[0]["request"].message_id == "om_live_ex2"


def test_delivery_stamp_fields_carry_the_interrupt_reason():
    """The ingress stamp fields (capture / hand-back / move / clear) all carry the reason,
    so a settled empty reply still finds its 已中断 terminal."""
    from types import SimpleNamespace

    from gateway.session_ingress import (
        _capture_delivery_stamps, _delivery_stamps, hand_back_delivery_stamps, move_delivery_stamps,
    )
    from gateway.run_turn_final_card import clear_final_card_stamps

    authority = SimpleNamespace()
    event = SimpleNamespace(_hermes_final_card_live_id="om_live",
                            _hermes_final_card_interrupt_reason=COPY_USER_STOP)
    _capture_delivery_stamps(authority, "a1", event)
    assert _delivery_stamps(authority)["a1"]["_hermes_final_card_interrupt_reason"] == COPY_USER_STOP

    target = SimpleNamespace()
    hand_back_delivery_stamps(authority, "a1", target)
    assert target._hermes_final_card_interrupt_reason == COPY_USER_STOP

    source, clone = SimpleNamespace(_hermes_final_card_interrupt_reason=COPY_TIMEOUT), SimpleNamespace()
    move_delivery_stamps(source, clone)
    assert clone._hermes_final_card_interrupt_reason == COPY_TIMEOUT
    assert not hasattr(source, "_hermes_final_card_interrupt_reason")

    clear_final_card_stamps(clone)
    assert not hasattr(clone, "_hermes_final_card_interrupt_reason")
