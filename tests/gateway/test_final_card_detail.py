"""v3.5: the live final-only card shows the REAL command/operation, never the output.

``safe_command_detail`` (gateway/run_turn_final_card_detail.py) is the gate every tool
call's single-line detail crosses before the recorder ever sees it:

* tool-name whitelist (credential-ish names and input-carrying tools yield "");
* terminal/execute_code take the RAW command/code text — never ``build_tool_preview``'s
  ``+ N command`` fold (the user asked for the real command);
* ``agent.redact.redact_sensitive_text(force=True)`` first, then this module's own
  group-chat blind-spot masks (sshpass/-p, glued db passwords, ``--secret-key``, head/tail
  mask collapse, high-entropy tokens …);
* single line, control/ANSI stripped, markdown-neutralized, head-truncated to 160 chars;
* 「宁可空不可漏」: text that STILL looks credential-shaped after cleaning returns "" —
  the line is not displayed at all rather than risk a leak into a group chat.

Tool OUTPUTS are never read — only the whitelisted tools' primary argument. The recorder
keeps ``running_details`` / ``last_detail`` / ``done_details`` bounded; the live-card
fingerprint covers the details so the card refreshes when the command changes.

v1.1.1 port (phase 2 round 1): the plugin-side layout tests import the feishu plugin
package as ``feishu_plugin`` (see ``_load_feishu_plugin``). Round 2a wired the gateway's
``progress_callback`` to the recorder (gateway/run_turn_progress.py), so the two
progress-wiring tests below drive the real seam.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ACTIVITY = {"categories": {"terminal": 2, "web": 1}, "elapsed_seconds": 63.0}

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
    # resolvable, and the member attribute (Platform.FEISHU) only exists after the first
    # value lookup (the adapter constructor normally does it at connect time).
    _Platform("feishu")
    if importlib.util.find_spec("lark_oapi") is not None:
        # Bind the adapter's lark SDK globals (the plugin's own conftest does the same), so
        # card rewrites build real SDK request objects in these tests.
        importlib.import_module(f"{package}.adapter")._load_lark_oapi()


_load_feishu_plugin()


def _detail(tool: str, args) -> str:
    from gateway.run_turn_final_card_detail import safe_command_detail

    return safe_command_detail(tool, args)


# ── C1: the real command, unfolded ────────────────────────────────────────────────────────


def test_safe_command_detail_terminal_shows_the_real_command():
    detail = _detail("terminal", {"command": "git status --short && git log -1"})
    assert "git status --short" in detail
    assert "git log -1" in detail
    assert "+ 1 command" not in detail, "the user wants the real command, not the fold"
    code = _detail("execute_code", {"code": "import os\nprint(os.environ)"})
    assert "import os" in code
    assert "print(os.environ)" in code
    assert "\n" not in code


# ── C2: shapes redact already covers stay masked ──────────────────────────────────────────


def test_safe_command_detail_masks_known_secret_shapes():
    cases = [
        # ENV assignment redact passes for short values + a Bearer header it masks.
        ('export FOO_TOKEN=abcd1234 && curl -H "Authorization: Bearer sk-live-XXXX" https://a.b',
         ["abcd1234", "sk-live-XXXX"]),
        ("my-tool --password hunter2 --token ghp_ABC", ["hunter2", "ghp_ABC"]),
        ("curl https://user:pw123@host/x", ["pw123"]),
        ("cat /tmp/k.pem <<'EOF'\n-----BEGIN PRIVATE KEY-----\nMIIEowIBAAAK\n"
         "-----END PRIVATE KEY-----\nEOF", ["MIIEowIBAAAK"]),
    ]
    for command, plaintexts in cases:
        detail = _detail("terminal", {"command": command})
        for plaintext in plaintexts:
            assert plaintext not in detail, f"secret {plaintext!r} survived the gate"
        assert detail, "masking keeps the command visible, it never blanks it wholesale"


# ── C3: redact's measured blind spots, masked by this module ─────────────────────────────


def test_safe_command_detail_masks_redaction_blind_spots():
    cases = [
        # sshpass -p (only docker login -p is scoped in agent/redact).
        ("sshpass -p 'hunter2' ssh root@1.2.3.4 'ls /root'", "hunter2", "sshpass -p ***"),
        ("sshpass -p hunter2 ssh root@1.2.3.4", "hunter2", "sshpass -p ***"),
        # Glued db-client passwords (mysql|psql|mongo(sh)).
        ("mysql -u root -pS3cretPW -e 'select 1'", "S3cretPW", "-p***"),
        ("psql -u root -pS3cretPW -c 'select 1'", "S3cretPW", "-p***"),
        ("mongosh --host x -pS3cretPW", "S3cretPW", "-p***"),
        # Secret-bearing env prefixes.
        ("SSHPASS=zzz ssh host", "zzz", "SSHPASS=***"),
        ("MYSQL_PWD=zzz mysql -e 1", "zzz", "MYSQL_PWD=***"),
        ("PGPASSWORD=zzz psql -c 1", "zzz", "PGPASSWORD=***"),
        # Flags whose values redact leaves alone.
        ("aws s3 ls --secret-key wJalrXUtnFEMI/K7MDENG", "wJalrXUtnFEMI", "--secret-key ***"),
        ("aws s3 ls --secret wJalrXUtnFEMI", "wJalrXUtnFEMI", "--secret ***"),
        ("mytool --private-key wJalrXUtnFEMI", "wJalrXUtnFEMI", "--private-key ***"),
        # A key file path named by -i/identity: the value is masked, not shown.
        ("ssh -i /tmp/k.pem host", "k.pem", "-i ***"),
        ("ssh -identity /home/u/key.pem host", "key.pem", "-identity ***"),
        # URL userinfo (redact already masks; the fallback masks the user too).
        ("curl https://user:pw123@host/x", "pw123", "https://***@"),
    ]
    for command, banned, expected in cases:
        detail = _detail("terminal", {"command": command})
        assert banned not in detail, f"blind-spot secret {banned!r} survived: {detail!r}"
        assert expected in detail, f"expected masked shape {expected!r} in: {detail!r}"


# ── C4: still-suspicious text is refused entirely ─────────────────────────────────────────


def test_safe_command_detail_refuses_suspicious_text_entirely():
    for command in (
        "my-tool --credential $(cat x)",       # a substitution-shaped credential value
        "tool --api-key=$(cat /tmp/k)",          # the =-form of the same shape
        "env SECRET_VALUE=${VAULT_PW} curl x",   # an un-maskable env reference
        "fetch --pass-key ${VAULT_PW} x",
    ):
        assert _detail("terminal", {"command": command}) == "", \
            f"still-credential-shaped text must not be displayed: {command!r}"
    # A MASKED shape (redact caught the header) stays visible — refusal is the backstop, not
    # a blanket ban on the words.
    assert "***" in _detail("terminal", {"command": 'curl -H "X-Auth-Token: abc123" https://x'})


# ── C5: outputs are never read ────────────────────────────────────────────────────────────


def test_safe_command_detail_never_reads_outputs():
    huge = "OUTPUT-" + "x" * 500
    detail = _detail("terminal", {"command": "git status", "preview": huge, "output": huge,
                                  "result": huge, "stdout": huge, "content": huge})
    assert detail == "git status"
    search = _detail("web_search", {"query": "飞书 审批", "preview": huge, "result": huge})
    assert search == "飞书 审批"
    assert "OUTPUT" not in detail and "OUTPUT" not in search


# ── C6: the tool whitelist ────────────────────────────────────────────────────────────────


def test_safe_command_detail_whitelist():
    assert _detail("browser_type", {"text": "hunter2"}) == ""
    assert _detail("computer_use", {"command": "ls"}) == ""
    assert _detail("fill_input", {"text": "typed secret"}) == ""
    assert _detail("vault_password_tool", {"query": "q"}) == ""
    assert _detail("fetch_auth_token", {"query": "q"}) == ""
    assert _detail("terminal", None) == "", "non-dict args yield no detail"
    assert _detail("terminal", "git status") == ""
    assert _detail("terminal", {}) == ""
    assert _detail("web_search", {"query": "飞书 文档"}) == "飞书 文档"
    assert _detail("read_file", {"path": "/etc/hosts"}) == "hosts"
    assert _detail("write_file", {"path": "/tmp/out.txt"}) == "/tmp/out.txt"


# ── C7: one line, bounded, markdown-neutral ───────────────────────────────────────────────


def test_safe_command_detail_single_line_and_bounded():
    heredoc = "python3 - <<'EOF'\nimport os\nprint('hi')\nEOF"
    detail = _detail("terminal", {"command": heredoc})
    assert "\n" not in detail, "a heredoc folds onto one readable line"
    assert "；" in detail, "newlines fold to the visible ； separator"
    assert "import os" in detail
    assert len(detail) <= 160
    assert not any(ord(ch) < 32 or ord(ch) == 127 for ch in detail)

    ansi = _detail("terminal", {"command": "echo \x1b[31mRED\x1b[0m done"})
    assert "\x1b" not in ansi and "RED" in ansi and "done" in ansi

    markdown = _detail("terminal", {"command": "echo `<at id=ou_x>` @all"})
    assert "`" not in markdown, "a backtick would break out of the code span"
    assert "<at id" not in markdown, "an unescaped mention could @ a user"
    assert "&lt;at id=ou_x>" in markdown
    assert "＠all" in markdown and "@all" not in markdown

    bounded = _detail("terminal", {"command": "echo " + "x" * 300})
    assert len(bounded) <= 160
    assert bounded.startswith("echo xxx")
    assert bounded.endswith("…"), "the head carries the information; the tail is cut"


# ── C11 (r2): adversarial credential leaks are masked or refused ─────────────────────────


_ADVERSARIAL_LEAKS = [
    # 1 net use: the bare positional after /user: is the password.
    ("net use Z: \\\\server\\share /user:DOMAIN\\admin hunter2 /persistent:no",
     "hunter2", "net use"),
    # 2 redis-cli -a, 3 unzip -P, 4 7z -p (glued), 5 az -p (spaced).
    ("redis-cli -a 'hunter2redis' --no-auth-warning INFO", "hunter2redis", "redis-cli"),
    ("unzip -P hunter2 secret.zip -d /tmp/x", "hunter2", "unzip"),
    ("7z a -phunter2 archive.7z dir/", "hunter2", "7z"),
    ("az login --service-principal -u http://app -p 'hunter2secret' --tenant t",
     "hunter2secret", "az"),
    # 6 npm login heredoc: every body line after the username is a prompt answer.
    ("npm login <<EOF\nmyuser\nhunter2\nmy@email\nEOF", "hunter2", "npm login"),
    # 7 sudo -S reads its password from the herestring.
    ("sudo -u deploy -S whoami <<< 'hunter2'", "hunter2", "sudo -u deploy -S whoami"),
    # 8 .netrc heredoc: `password <value>` on its own line.
    ("cat > ~/.netrc <<'EOF'\nmachine api.example.com\nlogin admin\npassword hunter2\nEOF",
     "hunter2", "cat"),
    # 9 security add-generic-password -w <value>.
    ("security add-generic-password -a svc -s name -w 'hunter2' -U", "hunter2", "security"),
]


@pytest.mark.parametrize("command,banned,expected", _ADVERSARIAL_LEAKS)
def test_adversarial_leaks_are_masked_or_refused(command, banned, expected):
    detail = _detail("terminal", {"command": command})
    assert banned not in detail, f"leak {banned!r} survived: {detail!r}"
    if detail:  # "" (refusal) equally satisfies 宁可空不可漏
        assert expected in detail, f"command word lost: {detail!r}"


def test_url_encoded_body_keeps_its_closing_quote():
    command = ("curl -d 'grant_type=password&username=admin&password=hunter2' "
               "https://sso.example.com/token")
    detail = _detail("terminal", {"command": command})
    assert "hunter2" not in detail
    assert "password=***'" in detail, "the closing quote must survive the mask"
    assert "grant_type=password&username=admin" in detail
    assert "sso.example.com/token" in detail


def test_single_mask_per_value():
    command = ("export GITHUB_TOKEN=ghp_XXXXXXXXXXXXXX charactersLONGVALUE0123456789 "
               "&& gh api user")
    detail = _detail("terminal", {"command": command})
    assert detail.count("***") == 1, f"one secret value = exactly one mask: {detail!r}"
    assert "gh api user" in detail


def test_public_key_recipient_is_not_masked():
    command = ("age -r age1qlgz0j8q3v5n7x9zabcde fghijklmnopqrstuvwxyz0123456789 "
               "-o out.age in.txt")
    detail = _detail("terminal", {"command": command})
    assert "***" not in detail, "a public key recipient is not a secret"
    assert "age1qlgz0j8q3v5n7x9zabcde" in detail
    assert "fghijklmnopqrstuvwxyz0123456789" in detail


def test_login_heredoc_body_is_masked():
    detail = _detail("terminal", {"command": "npm login <<EOF\nmyuser\nhunter2\nmy@email\nEOF"})
    assert "hunter2" not in detail
    assert "npm login <<EOF" in detail
    assert "myuser" in detail, "the username (first body line) stays legible"


def test_sudo_stdin_password_is_masked_not_refused():
    detail = _detail("terminal", {"command": "sudo -S apt update <<< 'hunter2'"})
    assert "hunter2" not in detail
    assert "sudo -S apt update" in detail, "masked, not refused"
    assert "***" in detail


# ── C12 (r2): the shapes that must KEEP displaying verbatim ──────────────────────────────


_STILL_DISPLAYED = [
    "mytool --password-file ~/.vp run",
    "cat config.yml | grep password_file",
    "cat ~/.config/gh/hosts.yml | grep oauth_token",
    "security find-generic-password -s gemini -a antigravity -w",
    "ssh -i ~/.ssh/id_ed25519 host",
    "scp -P 2222 a b",
    "mysql --password -e 1",
    "ssh -o PreferredAuthentications=password -o PubkeyAuthentication=no root@1.2.3.4 'uptime'",
]


@pytest.mark.parametrize("command", _STILL_DISPLAYED)
def test_safe_shapes_still_display_verbatim(command):
    assert _detail("terminal", {"command": command}) == command, "over-masking"


def test_search_query_about_default_passwords_still_displays():
    query = "default password for TP-Link Archer C20 admin login"
    assert _detail("web_search", {"query": query}) == query


def test_git_credential_helper_stays_refused():
    command = ("git -c credential.helper='!f() { echo password=hunter2; }; f' "
               "clone https://h/r.git")
    assert _detail("terminal", {"command": command}) == ""


# ── recorder: running_details / last_detail / done_details ────────────────────────────────


def test_recorder_tracks_running_last_and_done_details():
    from gateway.run_turn_final_card import TurnFinalCardRecorder

    recorder = TurnFinalCardRecorder()
    fresh = recorder.snapshot()
    assert fresh["running_details"] == []
    assert fresh["last_detail"] == ""
    assert fresh["done_details"] == []

    recorder.note_tool_started("terminal", "git status --short")
    recorder.note_tool_started("web_search", "飞书 审批")
    snapshot = recorder.snapshot()
    assert snapshot["running_details"] == ["git status --short", "飞书 审批"]
    assert snapshot["last_detail"] == "" and snapshot["done_details"] == []

    recorder.note_tool_finished("terminal")
    snapshot = recorder.snapshot()
    assert snapshot["running_details"] == ["飞书 审批"]
    assert snapshot["last_detail"] == "git status --short"
    assert snapshot["done_details"] == ["git status --short"]

    recorder.note_tool_finished("web_search")
    snapshot = recorder.snapshot()
    assert snapshot["running_details"] == []
    assert snapshot["last_detail"] == "飞书 审批"
    assert snapshot["done_details"] == ["git status --short", "飞书 审批"]

    # Same-name parallel calls: the EARLIEST open call finishes first (FIFO).
    recorder.note_tool_started("terminal", "cmd A")
    recorder.note_tool_started("terminal", "cmd B")
    recorder.note_tool_finished("terminal")
    snapshot = recorder.snapshot()
    assert snapshot["running_details"] == ["cmd B"]
    assert snapshot["last_detail"] == "cmd A"
    # A finish without a matching start stays a no-op, never negative.
    recorder.note_tool_finished("never_started")
    assert recorder.snapshot()["running_details"] == ["cmd B"]


def test_recorder_details_are_bounded_and_deduped():
    from gateway.run_turn_final_card import TurnFinalCardRecorder

    recorder = TurnFinalCardRecorder()
    recorder.note_tool_started("terminal", "same cmd")
    recorder.note_tool_started("terminal", "same cmd")
    recorder.note_tool_started("execute_code", "same cmd")
    assert recorder.snapshot()["running_details"] == ["same cmd"], "details dedupe"
    for index in range(6):
        recorder.note_tool_started("web_search", f"query {index}")
    assert len(recorder.snapshot()["running_details"]) == 3, "running details are bounded"

    # done_details keeps the newest 8 finished details.
    many = TurnFinalCardRecorder()
    for index in range(12):
        many.note_tool_started("terminal", f"cmd {index}")
        many.note_tool_finished("terminal")
    assert many.snapshot()["done_details"] == [f"cmd {index}" for index in range(4, 12)]

    # Non-tool activity records no detail, and the snapshot clips over-long details
    # defensively (the gate already caps 160 — this is the boundary re-check).
    quiet = TurnFinalCardRecorder()
    quiet.note_tool_started("clarify", "question text")
    quiet_snapshot = quiet.snapshot()
    assert quiet_snapshot["running_details"] == [] and quiet_snapshot["last_detail"] == ""

    fat = TurnFinalCardRecorder()
    fat.note_tool_started("terminal", "y" * 500)
    fat.note_tool_finished("terminal")
    fat_snapshot = fat.snapshot()
    assert all(len(item) <= 160 for item in fat_snapshot["done_details"])
    assert len(fat_snapshot["last_detail"]) <= 160


# ── C10: the fingerprint covers the details ───────────────────────────────────────────────


def test_live_card_fingerprint_includes_command_details():
    from gateway.run_turn_final_card import TurnLiveCardController

    fingerprint = TurnLiveCardController._fingerprint
    base = {"categories": {"terminal": 1}, "elapsed_seconds": 3.0, "running": [],
            "recent": ["执行命令"], "running_details": [], "last_detail": ""}
    assert fingerprint(base) != fingerprint({**base, "running_details": ["git status"]}), \
        "a new command starting must refresh the card"
    assert fingerprint(base) != fingerprint({**base, "last_detail": "git status"}), \
        "a command finishing must refresh the card"
    assert fingerprint(base) == fingerprint({**base, "elapsed_seconds": 3.4})
    # done_details render only on the FINAL card: not part of the live fingerprint.
    assert fingerprint(base) == fingerprint({**base, "done_details": ["x"]})


# ── progress_callback wiring (phase 2 round 2a: gateway/run_turn_progress.py) ─────────────


def _progress_runner(recorder):
    """A bare TurnRunner whose ctx carries only the fields ``progress_callback`` reads on
    the final-card path (the real seam: the recorder/live reads run before every gate)."""
    from gateway.run_turn_runner import TurnRunner

    ctx = SimpleNamespace(
        final_card_recorder=recorder,
        final_card_live=SimpleNamespace(note_progress=lambda: None),
        progress_queue=None, log_queue=None, _live_status_adapter=None,
        _run_still_current=lambda: True,
    )
    runner = object.__new__(TurnRunner)
    runner._ctx = ctx
    return runner


def test_progress_callback_feeds_gated_details_to_the_recorder():
    from gateway.run_turn_final_card import TurnFinalCardRecorder
    from gateway.run_turn_runner import TurnRunner

    recorder = TurnFinalCardRecorder()
    runner = _progress_runner(recorder)

    TurnRunner.progress_callback(runner, "tool.started", "terminal", "preview text",
                                 {"command": "git status --short"})
    snapshot = recorder.snapshot()
    assert snapshot["running_details"] == ["git status --short"]
    # The PREVIEW is never the source: a different preview, same args, same detail.
    TurnRunner.progress_callback(runner, "tool.completed", "terminal", None, None)
    snapshot = recorder.snapshot()
    assert snapshot["running_details"] == []
    assert snapshot["last_detail"] == "git status --short"

    TurnRunner.progress_callback(runner, "tool.started", "web_search", "irrelevant preview",
                                 {"query": "飞书 审批"})
    assert recorder.snapshot()["running_details"] == ["飞书 审批"]


def test_progress_callback_detail_failure_never_breaks_the_turn(monkeypatch):
    from gateway import run_turn_final_card_detail as detail_module
    from gateway.run_turn_final_card import TurnFinalCardRecorder
    from gateway.run_turn_runner import TurnRunner

    def _boom(tool_name, args):
        raise RuntimeError("gate exploded")

    monkeypatch.setattr(detail_module, "safe_command_detail", _boom)
    recorder = TurnFinalCardRecorder()
    runner = _progress_runner(recorder)

    TurnRunner.progress_callback(runner, "tool.started", "terminal", "p", {"command": "git status"})
    snapshot = recorder.snapshot()
    assert snapshot["running"] == ["执行命令"], "the call is still tallied"
    assert snapshot["running_details"] == [], "a gate failure degrades to no detail"


# ── plugin-side layout: the real command on the live card, in the final panel ─────────────


def test_build_progress_card_lists_real_commands():
    from feishu_plugin.final_only_card import build_progress_card

    activity = {**ACTIVITY, "running_details": ["git status --short",
                                                "curl -s https://open.feishu.cn/x"],
                "running": [], "recent": ["执行命令"], "last_detail": "", "done_details": []}
    content = build_progress_card(activity)["body"]["elements"][0]["content"]
    lines = content.split("\n")
    assert lines[0] == "正在处理 · 1 分 3 秒"
    assert "**正在执行**" in lines
    assert "- `git status --short`" in lines
    assert "- `curl -s https://open.feishu.cn/x`" in lines
    assert "**已执行**" not in lines and not any("×" in line for line in lines), \
        "no category counts on the live card (user request 2026-12-26)"
    assert lines == ["正在处理 · 1 分 3 秒", "", "**正在执行**",
                     "- `git status --short`", "- `curl -s https://open.feishu.cn/x`"]


def test_build_progress_card_between_steps_shows_the_last_detail():
    from feishu_plugin.final_only_card import build_progress_card

    activity = {"categories": {"terminal": 1}, "elapsed_seconds": 4.0, "running": [],
                "recent": ["执行命令"], "running_details": [], "last_detail": "git log -1",
                "done_details": []}
    content = build_progress_card(activity)["body"]["elements"][0]["content"]
    assert "- 上一条：`git log -1`" in content


def test_build_progress_card_dash_when_nothing_running_and_no_detail():
    from feishu_plugin.final_only_card import build_progress_card

    activity = {"categories": {"web": 1}, "elapsed_seconds": 4.0, "running": [],
                "recent": ["搜索网页"], "running_details": [], "last_detail": "",
                "done_details": []}
    content = build_progress_card(activity)["body"]["elements"][0]["content"]
    assert "**正在执行**\n- —" in content, "tools ran (whitelisted out): the honest dash line"


def test_build_final_only_card_is_the_answer_alone():
    """The final card no longer lists executed commands: its 执行详情 panel was removed on
    request (2026-12-27). The commands are on the live card while they run; the finished
    card carries the answer and nothing else."""
    from feishu_plugin.final_only_card import build_final_only_card

    activity = {"categories": {"terminal": 2, "web": 1}, "elapsed_seconds": 63.0,
                "done_details": ["git status --short", "飞书 审批 API 文档"]}
    card = build_final_only_card("最终答复", activity)
    assert card is not None
    assert card["body"]["elements"] == [{"tag": "markdown", "content": "最终答复"}]
    dumped = json.dumps(card, ensure_ascii=False)
    for gone in ("git status --short", "飞书 审批 API 文档", "用时", "执行详情", "collapsible_panel"):
        assert gone not in dumped, f"executed-command data rode the final card: {gone}"
