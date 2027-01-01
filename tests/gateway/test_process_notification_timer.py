"""Idle process notification consumption and independent retry deadlines."""
import contextlib
import queue
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.run import GatewayRunner
from tests.module_clock import install_module_clock


@contextlib.asynccontextmanager
async def _scope(evt):
    yield


@pytest.mark.asyncio
async def test_timer_drains_only_pending_events_and_stops(monkeypatch):
    from terminal_backends.process_registry import process_registry
    pending = queue.Queue()
    monkeypatch.setattr(process_registry, "completion_queue", pending)
    runner = SimpleNamespace(_running=True, _drain_watch_notifications=AsyncMock())
    ticks = []

    async def tick(interval):
        ticks.append(interval)
        if len(ticks) == 1:
            pending.put({"type": "completion", "session_id": "finished"})
        else:
            runner._running = False

    monkeypatch.setattr("gateway.run_notifications.asyncio.sleep", tick)
    await GatewayRunner._process_notification_watcher(runner)
    assert ticks == [30.0, 30.0]
    runner._drain_watch_notifications.assert_awaited_once_with(pending)


@pytest.mark.asyncio
async def test_completion_retry_does_not_starve_other_profile(monkeypatch):
    from terminal_backends.process_registry import process_registry
    monkeypatch.setattr(process_registry, "is_completion_consumed", lambda sid: False)
    from gateway import run_notifications
    install_module_clock(monkeypatch, run_notifications, now=100)
    pending = queue.Queue()
    refused = {"type": "completion", "session_id": "one", "session_key": "agent:a:telegram:dm:1"}
    other = {"type": "completion", "session_id": "two", "session_key": "agent:b:telegram:dm:2"}
    pending.put(refused)
    runner = SimpleNamespace(
        _completion_event_scope=_scope, _load_background_notifications_mode=lambda: "all",
        _enqueue_process_completion_notification=AsyncMock(side_effect=[False, True]),
        _inject_watch_notification=AsyncMock(),
        _requeue_refused_watch_event=GatewayRunner._requeue_refused_watch_event,
    )
    await GatewayRunner._drain_watch_notifications(runner, pending)
    assert refused["_watch_next_retry_at"] > 100
    assert refused["_watch_retry_step"] == 1
    pending.put(other)
    await GatewayRunner._drain_watch_notifications(runner, pending)
    assert runner._enqueue_process_completion_notification.await_count == 2
    assert pending.get_nowait() is refused
    assert pending.empty()


def test_startup_registers_process_notification_watcher(monkeypatch):
    monkeypatch.setattr("gateway.dependency_generation_exit.arm_dependency_generation_watcher", lambda _r: None)
    assert "_process_notification_watcher" in GatewayRunner._POST_RECONNECT_WATCHERS
    spawned = []
    runner = SimpleNamespace(
        _PRE_RECONNECT_WATCHERS=GatewayRunner._PRE_RECONNECT_WATCHERS,
        _POST_RECONNECT_WATCHERS=GatewayRunner._POST_RECONNECT_WATCHERS,
        _failed_platforms={},
        _spawn_reconnect_watcher=lambda: None,
        _start_owner_watchers=lambda: None,
        _drain_control_watcher=lambda: None,
        _spawn_supervised=lambda _fn, name, **_kw: spawned.append(name),
    )
    for name in (*GatewayRunner._PRE_RECONNECT_WATCHERS, *GatewayRunner._POST_RECONNECT_WATCHERS):
        setattr(runner, name, lambda: None)
    GatewayRunner._start_spawn_background_watchers(runner)
    assert "process_notification_watcher" in spawned


def test_queue_completion_carries_parent_session_id():
    from terminal_backends.process_registry import ProcessRegistry, ProcessSession
    reg = ProcessRegistry()
    session = ProcessSession(
        id="proc_test_parent",
        command="echo done",
        session_key="agent:main:feishu:dm:oc_1",
        parent_session_id="sess_parent_42",
        exited=True,
        exit_code=0,
    )
    reg._queue_completion(session)
    evt = reg.completion_queue.get_nowait()
    assert evt["type"] == "completion"
    assert evt["parent_session_id"] == "sess_parent_42"
