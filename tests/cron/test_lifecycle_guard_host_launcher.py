"""Prevent process-name cleanup from killing the gateway or its macOS launcher."""

import pytest

from cron.lifecycle_guard import contains_gateway_lifecycle_command_or_referenced_script as guard


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("command", [
    "pkill -9 osascript",
    "killall osascript",
    "pgrep osascript | xargs kill -9",
    "ps aux | grep osascript | grep -v grep | awk '{print $2}' | xargs -I{} kill -9 {} 2>/dev/null; echo done",
    "ps -eo pid,comm | grep python3 | awk '{print $1}' | xargs kill",
])
def test_process_name_cleanup_cannot_kill_host(command):
    assert guard(command)


@pytest.mark.parametrize("command", [
    "ps aux | grep osascript",
    "ps aux | grep osascript; kill -9 46544",
    "ps aux | grep osascript\nkill -9 46544",
    "ps aux | grep -v python | awk '{print $2}' | xargs kill",
    "ps aux | grep agent-browser | awk '{print $2}' | xargs kill",
    "kill -9 46544",
])
def test_read_only_and_scoped_cleanup_still_work(command):
    assert not guard(command)


@pytest.mark.platforms("macos")
def test_terminal_guard_rejects_original_cleanup(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from gateway import systemd_scope
    from tools.terminal_tool_guards import gateway_lifecycle_block
    import json

    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: True)
    result = gateway_lifecycle_block(
        command="ps aux | grep osascript | grep -v grep | awk '{print $2}' | xargs -I{} kill -9 {}",
        env=SimpleNamespace(cwd=str(tmp_path)), env_type="local", cwd=str(tmp_path),
        workdir=None, session_key="launcher-regression",
    )
    assert json.loads(result)["exit_code"] == 1
    assert "launcher" in json.loads(result)["error"]
