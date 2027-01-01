"""Behaviour contracts for the carried local-mode mem0 memory provider and plugin declarations."""
from __future__ import annotations

import builtins
import contextvars
from pathlib import Path

import pytest

from plugins.memory.mem0 import Mem0MemoryProvider
from pm.plugin_declarations import read_python_declaration


def test_mem0_provider_identity_and_availability_gates(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    provider = Mem0MemoryProvider()
    assert provider.name == "mem0"
    assert [s["name"] for s in provider.get_tool_schemas()] == [
        "mem0_profile", "mem0_search", "mem0_conclude",
    ]

    monkeypatch.setattr("plugins.memory.mem0.importlib.util.find_spec", lambda _name: None)
    assert provider.is_available() is False
    assert "mem0ai is not installed" in provider.unavailable_reason()

    monkeypatch.setattr("plugins.memory.mem0.importlib.util.find_spec", lambda _name: object())
    assert provider.is_available() is False
    assert "Google AI API key" in provider.unavailable_reason()

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-test-key-not-real")
    assert provider.is_available() is True
    assert provider.unavailable_reason() == ""


def test_mem0_import_error_surfaces_sys_path_and_traceback_diagnostics(tmp_path, monkeypatch):
    """Pins the carried PROD-CHECKOUT diagnostic hunk in Mem0MemoryProvider._get_client."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    provider = Mem0MemoryProvider()
    provider.initialize("sess-1")

    real_import = builtins.__import__

    def fail_mem0(name, *args, **kwargs):
        if name == "mem0" or name.startswith("mem0."):
            raise ImportError("simulated missing mem0 package")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_mem0)
    with pytest.raises(RuntimeError) as exc_info:
        provider._get_client()
    msg = str(exc_info.value)
    assert "mem0 import failed:" in msg
    assert "simulated missing mem0 package" in msg
    assert "sys.path[:4]=" in msg
    assert "tb:" in msg


def test_mem0_background_prefetch_and_sync_preserve_contextvars(tmp_path, monkeypatch):
    """queue_prefetch and sync_turn spawn context-propagating worker threads."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    scope_var: contextvars.ContextVar[str] = contextvars.ContextVar("mem0_test_scope", default="unbound")
    observed: dict[str, str] = {}

    class _FakeClient:
        def search(self, *, query, filters, top_k):
            observed["prefetch_scope"] = scope_var.get()
            observed["prefetch_query"] = query
            return {"results": [{"memory": "User prefers concise answers"}]}

        def add(self, messages, **filters):
            observed["sync_scope"] = scope_var.get()
            observed["sync_user"] = filters.get("user_id", "")

    provider = Mem0MemoryProvider()
    provider.initialize("sess-ctx", user_id="u-ctx")
    provider._client = _FakeClient()

    token = scope_var.set("profile-alpha")
    try:
        provider.queue_prefetch("concise", session_id="sess-ctx")
        block = provider.prefetch("concise", session_id="sess-ctx")
        provider.sync_turn(
            "hi", "hello", session_id="sess-ctx",
            messages=[{"role": "user", "content": "hi"}],
            turn_author={"user_id": "u-ctx"},
        )
        provider.shutdown()
    finally:
        scope_var.reset(token)

    assert "User prefers concise answers" in block
    assert observed["prefetch_scope"] == "profile-alpha"
    assert observed["sync_scope"] == "profile-alpha"
    assert observed["sync_user"] == "u-ctx"


def test_carried_plugin_manifests_declare_pm_pip_dependencies():
    repo_root = Path(__file__).resolve().parents[2]
    mem0_decl = read_python_declaration(repo_root / "plugins" / "memory" / "mem0")
    lc_decl = read_python_declaration(repo_root / "plugins" / "language_check")
    assert mem0_decl is not None
    assert {"mem0ai", "google-genai"} <= set(mem0_decl.requirements)
    assert lc_decl is not None
    assert "psycopg2-binary" in set(lc_decl.requirements)
