"""Behaviour contracts for the carried spawn_disclaim tool and its toolset/registry wiring."""
from __future__ import annotations

import json
import os
import stat

import tools.registry as tool_registry_mod
import tools.spawn_disclaim as spawn_disclaim_mod
import tools.toolsets as toolsets_mod


def test_spawn_disclaim_registered_in_core_toolsets_and_discovery_table():
    assert "tools.spawn_disclaim" in tool_registry_mod._TOOL_MODULES
    assert "spawn_disclaim" in toolsets_mod._HERMES_CORE_TOOLS
    assert "spawn_disclaim" in toolsets_mod.TOOLSETS["terminal"]["tools"]
    assert "spawn_disclaim" in tool_registry_mod.registry.get_tool_names_for_toolset("terminal")


def test_spawn_disclaim_availability_tracks_hermes_home_wrapper(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert spawn_disclaim_mod.check_spawn_disclaim_available() is False

    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir(parents=True)
    wrapper = scripts_dir / "spawn_disclaim"
    wrapper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(wrapper, 0o644)
    assert spawn_disclaim_mod.check_spawn_disclaim_available() is False

    os.chmod(wrapper, stat.S_IRWXU)
    assert spawn_disclaim_mod.check_spawn_disclaim_available() is True


def test_spawn_disclaim_validates_argv_and_executes_wrapper(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    missing_cmd = json.loads(spawn_disclaim_mod.handle_spawn_disclaim({}))
    assert "command is required" in missing_cmd["error"]

    relative_cmd = json.loads(spawn_disclaim_mod.handle_spawn_disclaim({"command": ["echo", "hi"]}))
    assert "absolute path" in relative_cmd["error"]

    no_wrapper = json.loads(spawn_disclaim_mod.handle_spawn_disclaim({"command": ["/bin/echo", "hi"]}))
    assert "not found or not executable" in no_wrapper["error"]

    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir(parents=True)
    wrapper = scripts_dir / "spawn_disclaim"
    wrapper.write_text(
        '#!/bin/sh\n'
        'timeout_s="$1"\n'
        'shift\n'
        'if [ "$1" = "/bin/timeout-sim" ]; then\n'
        '  printf "TIMEOUT: exceeded %ss\\n" "$timeout_s"\n'
        '  exit 1\n'
        'fi\n'
        'exec "$@"\n',
        encoding="utf-8",
    )
    os.chmod(wrapper, stat.S_IRWXU)

    ok = json.loads(spawn_disclaim_mod.handle_spawn_disclaim({
        "command": ["/bin/echo", "disclaimed-ok"],
        "timeout_s": 15,
    }))
    assert ok == {
        "exit_code": 0,
        "stdout": "disclaimed-ok\n",
        "stderr": "",
        "timed_out": False,
    }

    timed_out = json.loads(spawn_disclaim_mod.handle_spawn_disclaim({
        "command": ["/bin/timeout-sim"],
        "timeout_s": 7,
    }))
    assert timed_out["exit_code"] == 1
    assert timed_out["timed_out"] is True
    assert "TIMEOUT: exceeded 7s" in timed_out["stdout"]
