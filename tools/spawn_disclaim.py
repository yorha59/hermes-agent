"""spawn_disclaim tool: wrap the prebuilt ``~/.hermes/scripts/spawn_disclaim``
binary. The binary posix_spawns a child with
``responsibility_spawnattrs_setdisclaim`` so the child runs under its OWN TCC
responsibility (not Hermes's). That lets binaries with their own Full Disk
Access grant read TCC-protected directories (~/Downloads, ~/Desktop, ...) even
when the parent process lacks the grant. Typical use: run
``/Users/<user>/.local/share/uv/python/cpython-*/bin/python3.11`` for scripts
that read ~/Downloads."""

import json
import os
import subprocess

from tools.registry import registry

_DEFAULT_TIMEOUT_S = 120
_MAX_TIMEOUT_S = 1800


def _spawn_disclaim_binary() -> str:
    from hermes_constants import get_hermes_home
    return os.path.join(get_hermes_home(), "scripts", "spawn_disclaim")


def check_spawn_disclaim_available() -> bool:
    """The wrapper binary must exist (and be executable) at
    ``<hermes_home>/scripts/spawn_disclaim``."""
    path = _spawn_disclaim_binary()
    return os.path.isfile(path) and os.access(path, os.X_OK)


def handle_spawn_disclaim(args: dict) -> str:
    """Run argv[0] under the TCC-responsibility-disclaiming wrapper."""
    command = args.get("command") or []
    if not isinstance(command, list) or not command:
        return json.dumps({
            "error": "command is required: a non-empty argv array whose first item "
                     "is the absolute path of the executable to run.",
        }, ensure_ascii=False)
    if not all(isinstance(item, str) for item in command):
        return json.dumps({
            "error": "command must be an array of strings (argv form).",
        }, ensure_ascii=False)
    if not os.path.isabs(command[0]):
        return json.dumps({
            "error": f"command[0] must be an absolute path, got {command[0]!r}.",
        }, ensure_ascii=False)

    try:
        timeout_s = int(args.get("timeout_s", _DEFAULT_TIMEOUT_S))
    except (TypeError, ValueError):
        return json.dumps({"error": "timeout_s must be an integer."}, ensure_ascii=False)
    timeout_s = max(1, min(timeout_s, _MAX_TIMEOUT_S))

    binary = _spawn_disclaim_binary()
    if not check_spawn_disclaim_available():
        return json.dumps({
            "error": (
                f"spawn_disclaim wrapper binary not found or not executable at {binary!r}. "
                "Rebuild/install it (scripts/spawn_disclaim) before using this tool."
            ),
        }, ensure_ascii=False)

    try:
        proc = subprocess.run(
            [binary, str(timeout_s), *command],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s + 30,  # wrapper-enforced timeout plus slack
        )
        exit_code = proc.returncode
        stdout, stderr = proc.stdout, proc.stderr
        # The wrapper signals its timeout as: stdout marker "TIMEOUT:" + exit code 1.
        timed_out = "TIMEOUT:" in stdout
    except subprocess.TimeoutExpired as exc:
        exit_code = -1
        stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        timed_out = True
    except OSError as exc:
        return json.dumps({
            "error": f"failed to execute {binary!r}: {exc}",
        }, ensure_ascii=False)

    return json.dumps({
        "exit_code": exit_code,
        "stdout": stdout,
        "stderr": stderr,
        "timed_out": timed_out,
    }, ensure_ascii=False)


SPAWN_DISCLAIM_SCHEMA = {
    "name": "spawn_disclaim",
    "description": (
        "Run a command with the macOS TCC responsibility chain broken. "
        "Uses responsibility_spawnattrs_setdisclaim so the child process runs under its OWN "
        "TCC permissions instead of inheriting the agent's. Use this for commands that "
        "must read TCC-protected directories such as ~/Downloads, ~/Desktop or "
        "~/Documents when the target executable itself holds the needed grant (e.g. a "
        "uv-managed python with Full Disk Access) but Hermes does not. The command runs "
        "synchronously with a timeout; stdout, stderr and the exit code are returned."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "command": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "argv-form command to run; the first item MUST be the executable's "
                    "absolute path (e.g. "
                    "'/Users/sichengzu/.local/share/uv/python/cpython-3.11.15-macos-aarch64-none/bin/python3.11')."
                ),
            },
            "timeout_s": {
                "type": "integer",
                "description": "Timeout in seconds (default 120, max 1800). On timeout the child is killed.",
                "default": 120,
                "maximum": 1800,
            },
        },
        "required": ["command"],
    },
}


registry.register(
    name="spawn_disclaim",
    toolset="terminal",
    schema=SPAWN_DISCLAIM_SCHEMA,
    handler=lambda args, **kw: handle_spawn_disclaim(args),
    check_fn=check_spawn_disclaim_available,
    emoji="🔓",
)
