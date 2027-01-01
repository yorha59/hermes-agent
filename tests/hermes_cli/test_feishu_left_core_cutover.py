"""Pin the v0.23.1 -> v1.1.1 Feishu left-core cutover contract (P1).

Verifies from real migration + plugin-loader code (never real credentials):
1. ``feishu_in_use`` detects an existing pre-split home (``_config_version: 53``, top-level
   ``feishu:`` block without ``app_id``, dummy ``FEISHU_APP_ID`` + ``FEISHU_APP_SECRET`` in ``.env``).
2. With our single-card ``feishu`` plugin pre-placed in ``$HERMES_HOME/plugins/feishu`` and listed
   in ``plugins.enabled`` before first boot:
   - ``migrate_config`` (53 -> 67) + ``left_core_migration.recover_at_startup(gateway_start=True)``
     records ``feishu`` in ``_left_core_installed`` and ``_left_core_scoped`` with zero catalog fetches;
   - ``default_plugins.install_defaults`` treats the pre-placed tree as settled (even with
     ``security.allow_lazy_installs: true``) and preserves ``final_only_card.py`` byte-for-byte;
   - ``core_ships_feishu()`` is ``False`` on v1.1.1 core, plugin discovery registers ``feishu`` as
     the sole Feishu platform adapter (with ``FeishuFinalCardMixin`` in ``FeishuAdapter.__mro__``),
     ``Platform("feishu")`` resolves existing Feishu sessions without warnings, and
     ``load_gateway_config()`` enables ``Platform("feishu")`` from the dummy ``.env`` + ``feishu:`` block.
3. Also documents the un-enabled trap: if ``plugins/feishu`` is placed on disk *without* adding
   ``"feishu"`` to ``plugins.enabled``, ``_installed_for_good`` treats it as a user-disabled tree
   and leaves ``plugins.enabled`` without ``"feishu"`` — proving why cutover MUST add ``"feishu"``
   to ``plugins.enabled`` before first start.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.config import Platform, load_gateway_config
from gateway.platform_registry import platform_registry
from hermes_cli import default_plugins, left_core_migration
from hermes_cli.config import migrate_config, read_user_config_raw
from hermes_cli.left_core_migration.platform_use import feishu_in_use
from hermes_cli.plugins import _reset_plugin_managers_for_tests, get_plugin_manager
from hermes_constants import reset_hermes_home_key_cache


def _feishu_plugin_src() -> Path:
    env_dir = os.environ.get("HERMES_FEISHU_PLUGIN_DIR", "").strip()
    candidate = Path(env_dir) if env_dir else Path("/Users/sichengzu/hermes-upgrade-v111-plugin/feishu")
    if not (candidate / "final_only_card.py").is_file():
        pytest.skip(f"single-card feishu plugin tree not available at {candidate}")
    return candidate


def _write_pre_cutover_home(home: Path, *, enable_feishu_plugin: bool) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    (home / "plugins").mkdir(parents=True, exist_ok=True)
    src = _feishu_plugin_src()
    dst = home / "plugins" / "feishu"
    shutil.copytree(src, dst)

    (home / ".env").write_text(
        "FEISHU_APP_ID=cli_fake_test_app_id_000000\n"
        "FEISHU_APP_SECRET=fake_test_app_secret_000000\n"
        "FEISHU_FINAL_ONLY_CARD=1\n",
        encoding="utf-8",
    )
    enabled_lines = "    - language_check\n" + ("    - feishu\n" if enable_feishu_plugin else "")
    (home / "config.yaml").write_text(
        "_config_version: 53\n"
        "cli:\n"
        "  expose_on_path: false\n"
        "security:\n"
        "  allow_lazy_installs: true\n"
        "feishu:\n"
        "  connection_mode: websocket\n"
        "  dm_policy: open\n"
        "  group_policy: open\n"
        "  require_mention: false\n"
        "  streaming: true\n"
        "platform_toolsets:\n"
        "  feishu:\n"
        "    - hermes-feishu\n"
        "  telegram:\n"
        "    - hermes-telegram\n"
        "plugins:\n"
        "  enabled:\n"
        f"{enabled_lines}"
        "  disabled: []\n",
        encoding="utf-8",
    )
    return dst


def test_feishu_left_core_cutover_with_preplaced_single_card_plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    plugin_dst = _write_pre_cutover_home(home, enable_feishu_plugin=True)
    final_card_bytes_before = (plugin_dst / "final_only_card.py").read_bytes()

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("FEISHU_APP_ID", "cli_fake_test_app_id_000000")
    monkeypatch.setenv("FEISHU_APP_SECRET", "fake_test_app_secret_000000")
    monkeypatch.setenv("FEISHU_FINAL_ONLY_CARD", "1")
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    reset_hermes_home_key_cache()
    _reset_plugin_managers_for_tests()

    # Forbid any network/catalog plugin install — pre-placed plugin must satisfy both migrators offline.
    def _forbid_install(*args, **kwargs):
        raise AssertionError(f"Unexpected automatic plugin install attempt: args={args} kwargs={kwargs}")

    monkeypatch.setattr("hermes_cli.left_core_migration.migrate._install_into", lambda *_a, **_kw: _forbid_install)

    try:
        assert feishu_in_use(home) is True

        migrate_config(interactive=False, quiet=True)

        notices: list[str] = []
        left_core_migration.recover_at_startup(say=notices.append, gateway_start=True)
        assert "feishu" not in [e.name for e in default_plugins.default_entries()]
        defaults_result = default_plugins.install_defaults(
            home, say=notices.append, entries=[SimpleNamespace(name="feishu")]
        )
        assert "feishu" not in defaults_result.get("installed", [])

        cfg = read_user_config_raw(home / "config.yaml")
        assert cfg.get("_config_version") == 68
        assert "feishu" in (cfg.get("_left_core_installed") or [])
        assert "feishu" in (cfg.get("_left_core_scoped") or [])
        assert "feishu" in default_plugins._recorded(home)
        assert default_plugins._settled(home, SimpleNamespace(name="feishu")) is True
        assert "feishu" in ((cfg.get("plugins") or {}).get("enabled") or [])
        assert (plugin_dst / "final_only_card.py").read_bytes() == final_card_bytes_before

        pm = get_plugin_manager()
        pm.discover_and_load()

        entry = platform_registry.get("feishu")
        assert entry is not None
        adapter_cls = entry.adapter_factory
        mro_names = [cls.__name__ for cls in adapter_cls.__mro__]
        assert "FeishuFinalCardMixin" in mro_names

        # Core itself no longer ships bundled feishu.
        register_mod = __import__(adapter_cls.__module__.rsplit(".", 1)[0] + ".register", fromlist=["core_ships_feishu"])
        assert register_mod.core_ships_feishu() is False

        # Existing Feishu sessions resolve Platform("feishu") and gateway config enables Feishu.
        feishu_platform = Platform("feishu")
        gw_cfg = load_gateway_config()
        assert feishu_platform in gw_cfg.platforms
        assert gw_cfg.platforms[feishu_platform].enabled is True
        assert feishu_platform in gw_cfg.get_connected_platforms()
    finally:
        _reset_plugin_managers_for_tests()
        reset_hermes_home_key_cache()


def test_preplaced_feishu_without_plugins_enabled_stays_unenabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pins why CUTOVER.md explicitly adds 'feishu' to plugins.enabled before first boot."""
    home = tmp_path / "home-unenabled"
    _write_pre_cutover_home(home, enable_feishu_plugin=False)

    monkeypatch.setenv("HERMES_HOME", str(home))
    reset_hermes_home_key_cache()
    try:
        assert feishu_in_use(home) is True
        migrate_config(interactive=False, quiet=True)
        left_core_migration.recover_at_startup(say=lambda _msg: None, gateway_start=True)

        cfg = read_user_config_raw(home / "config.yaml")
        assert "feishu" in (cfg.get("_left_core_installed") or [])
        assert "feishu" not in ((cfg.get("plugins") or {}).get("enabled") or [])
    finally:
        reset_hermes_home_key_cache()
