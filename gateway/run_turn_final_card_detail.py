"""The group-chat gate for the final-only card's real-command details (v3.5).

The user asked (2026-12-26) that the live card show the REAL command or operation being
executed — the terminal command, the code, the search query, the file being touched — but
never the tool's OUTPUT. A Feishu group chat is a much wider audience than a terminal or
a log line, so the text crosses this dedicated gate before the recorder ever sees it:

    whitelist -> raw text / build_tool_preview -> redact -> blind-spot masks ->
    refusal check -> single-line fold -> markdown neutralization -> head truncation

The masks run on the real (multi-line) text — heredoc bodies, herestrings and ``net use``
positional passwords are structural shapes — and the refusal check runs BEFORE the fold
so line-based backstops still see the layout.

Why not just ``agent.redact.redact_sensitive_text(force=True)``: it is built for logs and
approval prompts, and measured blind spots remain (verified on this tree):

* ``sshpass -p 'hunter2' ssh …`` — ``-p`` is only scoped to ``docker login`` there;
* ``mysql|psql|mongosh -p<PASSWORD>`` — glued short-flag passwords pass verbatim;
* ``--secret-key VALUE`` / ``--private-key VALUE`` — not in the flag table;
* head/tail masks (``sk-liv***wxyz``) keep ~10 identifiable characters by design — fine
  for a log, not for a group chat;
* short ENV values (``FOO_TOKEN=abcd1234``) are judged non-opaque and pass through.

This module layers its own conservative regexes over those gaps and then applies the
「宁可空不可漏」 rule: text that STILL looks credential-shaped after cleaning yields ""
— the line is simply not displayed. The masks themselves are deliberately over-broad
(a masked port or config value costs a cosmetic character, a leaked password does not),
and the high-entropy rule is deliberately under-broad (it refuses to touch anything that
looks like a path, version or git sha — a missed mask falls through to the refusal rule,
a wrongly swallowed command never comes back).

Tool OUTPUTS are never read: only the whitelisted tools' primary argument enters, and
``preview``/``result``-style keys are ignored by construction.
"""

from __future__ import annotations

import re
from typing import Any

# The single line the card ever shows; over-long text keeps its head (the beginning of a
# command carries the intent, the tail is usually arguments) plus an ellipsis.
_MAX_DETAIL_CHARS = 160
_HEAD_KEEP_CHARS = 140

# Tools whose PRIMARY ARGUMENT is safe to show as a one-line "what is being executed".
# Everything else (browser_type/computer_use/fill_input — tools whose arguments ARE typed
# user text or credentials — and any credential-ish name) yields no detail at all.
_DETAIL_TOOLS = frozenset({
    "terminal", "execute_code", "web_search", "web_extract", "read_file", "write_file",
    "edit_file", "patch", "search_files", "delegate_task", "browser_exec", "skill_view",
    "memory", "mem0_search", "tool_search", "cronjob_manage", "process_manage",
})
_TOOL_NAME_FORBIDDEN_RE = re.compile(r"(?i)(?:password|secret|token|credential|login|auth)")

# ── redact blind-spot masks (this module's own regexes; agent/redact.py stays untouched) ──

# ``sshpass -p <value>`` — the value is quoted or bare; quoted or not, it is the password.
_SSHPASS_P_RE = re.compile(r"(?i)(\bsshpass\s+-p\s*)(\"[^\"]*\"|'[^']*'|\S+)")
# Secret-bearing env prefixes whose VALUE is the credential itself.
_ENV_SECRET_PREFIX_RE = re.compile(
    r"(?i)\b((?:SSHPASS|MYSQL_PWD|PGPASSWORD)\s*=)(\"[^\"]*\"|'[^']*'|\S+)")
# Any KEY=value whose KEY carries a secret keyword: mask the VALUE (redact passes short
# values like FOO_TOKEN=abcd1234 through as "not opaque" — a group chat cannot rely on
# that heuristic). MAX_TOKENS=4096 gets masked too: cosmetic, accepted. URL query params
# (?token=…) land here as well — they must not ride a card either.
_ENV_KEYWORD_ASSIGN_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])([A-Za-z0-9_]{0,40}(?:pass|pwd|secret|token|credential"
    r"|api[_-]?key|apikey)[A-Za-z0-9_]{0,40})\s*=\s*(\"[^\"]*\"|'[^']*'|\S+)")
# db clients whose glued ``-p<PASSWORD>`` short flag redact does not know. Scoped to the
# command segment containing the client word so an ``ssh -p2222`` port in a sibling
# segment survives. A glued numeric port (``psql -p5432``) masks too: conservative, and
# display-only. Space-separated ``-p 5432`` (the common port shape) is never touched.
_DB_CLI_WORD_RE = re.compile(r"(?i)\b(?:mysql|mysqldump|mariadb|psql|mongosh|mongo)\b")
_SEGMENT_SPLIT_RE = re.compile(r"(\n|&&|\|\||;|\|)")
_DB_GLUED_PW_RE = re.compile(r"(?i)(\s-p)(?=[^\s])\S*")
# Flag values redact leaves alone (its table has --secret but not --secret-key).
_SECRET_FLAG_VALUE_RE = re.compile(
    r"(?i)((?:--secret-key|--private-key|--secret)\s+)(\"[^\"]*\"|'[^']*'|\S+)")
# Basic-auth ``-u/--user user:password`` (curl & friends): the user:password token as a
# whole — a lone username (``psql --user postgres``, no colon) never matches.
_BASIC_AUTH_FLAG_RE = re.compile(r"(?i)((?<![\w-])(?:-u|--user)\s+)([^\s]*:[^\s]*)")
# A key file named by -i/identity: the path is masked (the value, not the command).
# ``curl -i https://host/key.pem`` is excluded: a URL is a fetch, not a key reference.
_IDENTITY_PEM_RE = re.compile(
    r"(?i)((?<![\w-])(?:-i|-identity|identity)\s+)(?!(?:https?|ftp)://)([^\s]*\.pem\b\S*)")
# URL userinfo (redact already masks the password; the fallback hides the user too).
_URL_USERINFO_RE = re.compile(r"(?i)(https?://)([^\s/@]+:[^\s/@]+)@")
# A head/tail mask from redact (``sk-liv***wxyz``) still exposes ~10 characters — a group
# chat gets the full ``***`` instead.
_PARTIAL_MASK_RE = re.compile(r"[A-Za-z0-9_\-]*\*{3}[A-Za-z0-9_\-]*")
# High-entropy blobs: ≥20 chars, no separators (``/`` or ``.`` excluded — paths, versions
# and file names never match), mixed case AND a digit, and not a 40-hex git sha.
_HIGH_ENTROPY_WORD_RE = re.compile(r"[\"']?[A-Za-z0-9_-]{20,}[\"']?")
_GIT_SHA_RE = re.compile(r"[0-9a-f]{40}")

# ── v3.5 (r2): positional / heredoc / keyword-shaped credential blind spots ───────────

# M1: a bare credential keyword followed by its value (``password hunter2``,
# ``password: x``, ``token=abc``). The value keeps its quotes (``'hunter2'`` -> ``'***'``)
# and a swallowed closing quote survives (``…password=hunter2'`` -> ``password=***'``).
# Flags, paths, URL parameters, stopwords, already-masked values and substitution
# references are left for the dedicated segment rules and the refusal backstop.
_CRED_KEYWORD_VALUE_RE = re.compile(
    r"(?i)\b(?P<key>password|passwd|passphrase|pass|pwd|secret|token|credential"
    r"|api[_-]?key|apikey)\b\s*[:=]?\s*"
    r"(?P<value>\"[^\"]*\"|'[^']*'|[^&\s;,]+)")
_VALUE_STOPWORDS = frozenset({
    "for", "of", "in", "on", "to", "is", "was", "and", "or", "the", "a", "my", "your",
    "with", "from", "by", "at", "reset", "change", "prompt", "file", "manager", "policy",
    "authentication", "login", "field", "name", "hash", "strength",
})
# M2: per-command short password flags (scoped to the owning command segment's word, so
# a sibling ``scp -P 2222`` port or ``psql -w`` is never touched). Glued or spaced.
_SHORT_FLAG_PASSWORD = {
    "redis-cli": ("-a",),
    "unzip": ("-P",),
    "az": ("-p",),
    "7z": ("-p",),
    "7za": ("-p",),
}
_OPENSSL_PASS_RE = re.compile(r"(?i)((?<![\w-])-pass(?:in|out)?\s+pass:)(\S+)")
_SMB_USER_RE = re.compile(r"(?i)((?<![\w-])-U\s*)(\"[^\"]*\"|'[^']*'|\S+)")
# M3: structural shapes — net use positional, sudo -S stdin, login heredoc, security -w.
_NET_USE_RE = re.compile(r"(?i)\buse\b")
_SUDO_WORD_RE = re.compile(r"(?i)\bsudo\b")
_SUDO_S_FLAG_RE = re.compile(r"(?i)(?<![\w-])-S\b")
_HERESTRING_VALUE_RE = re.compile(r"(<<<\s*)(\"[^\"]*\"|'[^']*'|\S+)")
_LOGIN_HEREDOC_RE = re.compile(
    r"(?is)(?P<head>\b(?:npm|pnpm|yarn|pip|pip3|docker|gh|huggingface-cli|twilio|vault)"
    r"\s+(?:auth\s+)?login\b[^\n]*?<<-?\s*['\"]?EOF['\"]?[ \t]*)\n"
    r"(?P<body>.*?)(?=\n[ \t]*EOF\b|\Z)")
_SECURITY_ADD_PW_RE = re.compile(r"(?i)\badd-(?:generic|internet)-password\b")
_SECURITY_W_VALUE_RE = re.compile(
    r"(?i)((?<![\w-])-w\s+)(\"[^\"]*\"|'[^']*'|[^&\s;,]+)")
_ECHO_WORDS = frozenset({"echo", "printf"})
_COMMAND_SKIP_WORDS = frozenset({"sudo", "env", "nohup", "nice", "stdbuf", "command", "time"})
# M4: the refusal backstop — a residual keyword-shaped value, or a quoted secret on the
# line right after a credential-keyword line (a heredoc body the M3 rules somehow missed).
_RESIDUAL_CRED_RE = re.compile(
    r"(?i)\b(?P<key>password|passwd|passphrase|pwd|secret|token|credential|api[_-]?key)\b"
    r"\s*[:=]?\s*['\"]?(?P<value>[A-Za-z0-9!@#$%^&*._-]{6,})")
_KEYWORD_LINE_RE = re.compile(
    r"(?i)\b(?:password|passwd|passphrase|pass|pwd|secret|token|credential"
    r"|api[_-]?key|apikey)\b")
_QUOTED_SECRET_LINE_RE = re.compile(r"[\"'][^\"'\s]{5,}[\"']")
_ADJACENT_MASK_RE = re.compile(r"\*{3}(?:\s+\*{3})+")

# ANSI escapes and control characters never reach a card payload (newline is folded
# separately, so it is not stripped here).
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_CONTROL_RE = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f\u200b-\u200f\u2028\u2029\ufeff]")

# The refusal heuristic (宁可空不可漏): a keyword-shaped assignment whose value is not a
# clean mask (``***`` + closing quotes at most — a spliced ``***;`` is still suspicious),
# or a credential flag fed by a substitution/command splice redact deliberately preserves
# (``--credential $(cat x)``) — the whole detail is dropped, not displayed. A bare ``<``
# redirect (``sudo -S apt update <<< 'pw'``) is NOT a substitution; only ``<(…)`` is.
_SUSPICIOUS_ASSIGN_RE = re.compile(
    r"(?i)(pass|pwd|secret|token|credential|api[_-]?key|apikey)\S*\s*[=:]\s*(\S+)")
_SUSPICIOUS_SUBST_FLAG_RE = re.compile(
    r"(?i)(?<![\w-])(?:--?[\w-]*)?(?:pass|pwd|secret|token|credential|api[_-]?key|apikey)"
    r"[\w-]*\s+(?:[$%{]|<\()")


def safe_command_detail(tool_name: Any, args: Any) -> str:
    """The single-line, group-chat-safe text of WHAT a tool call is executing ("" = none).

    The text is the tool's primary argument (never its output), passed through
    ``redact_sensitive_text(force=True)`` plus this module's blind-spot masks, folded to
    one line, markdown-neutralized and head-truncated. Anything that still looks like a
    credential after all that returns "" — the line is not shown at all.
    """
    name = str(tool_name or "").strip()
    if not isinstance(args, dict) or name not in _DETAIL_TOOLS:
        return ""
    if _TOOL_NAME_FORBIDDEN_RE.search(name):
        return ""  # belt and braces: a whitelist entry must never carry a credential name
    text = _detail_text(name, args)
    if not text:
        return ""
    cleaned = _clean(text)
    if not cleaned or _still_suspicious(cleaned):
        return ""
    return _fold_and_bound(cleaned)


def _detail_text(name: str, args: dict) -> str:
    """The raw WHAT: the real command/code for terminal tools (never build_tool_preview's
    ``+ N command`` fold — the user asked for the real command), the preview text for the
    rest, falling back to the first standard argument key."""
    if name in ("terminal", "execute_code"):
        return str(args.get("command") or args.get("code") or "")
    from agent.display import build_tool_preview

    preview = build_tool_preview(name, args, max_len=600)
    if preview:
        return str(preview)
    for key in ("query", "command", "code", "path", "pattern"):
        value = args.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _clean(text: str) -> str:
    """redact -> blind-spot masks, newline structure preserved: the heredoc/positional
    rules read the real line layout, the refusal check runs before the fold."""
    from agent.redact import redact_sensitive_text

    text = redact_sensitive_text(str(text), force=True)
    text = _PARTIAL_MASK_RE.sub("***", text)
    text = _mask_value(_SSHPASS_P_RE, text)
    text = _mask_value(_ENV_SECRET_PREFIX_RE, text)
    text = _mask_cred_keyword_values(text)
    text = _mask_value(_ENV_KEYWORD_ASSIGN_RE, text)
    text = _mask_db_glued_passwords(text)
    text = _mask_short_flag_passwords(text)
    text = _mask_net_use_passwords(text)
    text = _mask_sudo_stdin_passwords(text)
    text = _mask_login_heredoc_bodies(text)
    text = _mask_security_w_values(text)
    text = _mask_value(_SECRET_FLAG_VALUE_RE, text)
    text = _mask_value(_BASIC_AUTH_FLAG_RE, text)
    text = _mask_value(_IDENTITY_PEM_RE, text)
    text = _URL_USERINFO_RE.sub(r"\1***@", text)
    text = _mask_high_entropy(text)
    return _ADJACENT_MASK_RE.sub("***", text)


def _mask_value(pattern: re.Pattern, text: str) -> str:
    """Mask each pattern's LAST group (the value) to ``***``, keeping the flag/key text.

    Every pattern above ends in its value group, and none of their groups is optional, so
    the last group number is the value. Already-masked values are left alone so earlier
    passes stay readable.
    """
    def _sub(match: re.Match[str]) -> str:
        value_index = match.re.groups
        value = match.group(value_index) or ""
        # Already masked, or a substitution reference redact deliberately preserves
        # ($VAR, $(…), <…>): leave those for the refusal rule — a credential keyword fed
        # by a substitution is never displayed, masked or not.
        if value[:1] in {"*", "«", "$", "<", "{", "%"}:
            return match.group(0)
        whole = match.group(0)
        start = match.start(value_index) - match.start(0)
        end = match.end(value_index) - match.start(0)
        return whole[:start] + "***" + whole[end:]
    return pattern.sub(_sub, text)


def _mask_db_glued_passwords(text: str) -> str:
    if not _DB_CLI_WORD_RE.search(text):
        return text
    parts = _SEGMENT_SPLIT_RE.split(text)
    for index in range(0, len(parts), 2):  # even indices are the command segments
        if _DB_CLI_WORD_RE.search(parts[index]):
            parts[index] = _DB_GLUED_PW_RE.sub(r"\g<1>***", parts[index])
    return "".join(parts)


# ── v3.5 (r2) mask helpers ──────────────────────────────────────────────────────────────


def _mask_token(value: str) -> str:
    """``'hunter2'`` -> ``'***'`` (quotes kept); ``hunter2'`` -> ``***'`` (a swallowed
    closing quote survives so the card line keeps balanced quotes)."""
    if len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
        return f"{value[0]}***{value[0]}"
    if value[:1] not in "\"'" and value[-1:] in ("'", '"'):
        return "***" + value[-1]
    return "***"


def _maskable_value(inner: str) -> bool:
    """A value worth masking: carries an alphanumeric, and is not already a mask, a
    substitution reference, a flag name or a path — those belong to the segment rules or
    the refusal backstop."""
    if not inner or not any(ch.isalnum() for ch in inner):
        return False
    return inner[:1] not in {"*", "«", "$", "<", "{", "%", "-", "~", "."} and "/" not in inner


def _mask_flag_value(match: re.Match[str]) -> str:
    """Sub for the spaced short-flag / security -w value groups: quote-preserving mask."""
    value = match.group(2)
    if not _maskable_value(value.strip("\"'")):
        return match.group(0)
    return match.group(1) + _mask_token(value)


def _command_word(segment: str) -> str:
    """The segment's command word: env prefixes and wrappers (sudo/env/nohup…) skipped,
    path basenames taken, ``.exe`` trimmed — so ``MYSQL_PWD=x mysql -p…`` still resolves."""
    for token in segment.strip().split():
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=\S*", token):
            continue
        if token.lower() in _COMMAND_SKIP_WORDS:
            continue
        word = re.split(r"[\\/]", token.lower())[-1]
        return word.removesuffix(".exe")
    return ""


def _mask_cred_keyword_values(text: str) -> str:
    """M1: mask the value after a bare credential keyword, quotes preserved."""
    def _sub(match: re.Match[str]) -> str:
        value = match.group("value")
        inner = value.strip("\"'")
        keyword = match.group("key").lower()
        key_pos = match.start("key")
        # the keyword itself is an option's value (ssh -o PreferredAuthentications=…)
        if key_pos and match.string[key_pos - 1] in "=:":
            return match.group(0)
        if inner.lower() in _VALUE_STOPWORDS or inner.lower() == keyword:
            return match.group(0)
        if not _maskable_value(inner):
            return match.group(0)
        offset = match.start("value") - match.start(0)
        return match.group(0)[:offset] + _mask_token(value)
    return _CRED_KEYWORD_VALUE_RE.sub(_sub, text)


def _mask_short_flag_passwords(text: str) -> str:
    """M2: per-command short password flags, scoped to the owning command segment."""
    parts = _SEGMENT_SPLIT_RE.split(text)
    for index in range(0, len(parts), 2):
        segment = parts[index]
        word = _command_word(segment)
        flags = _SHORT_FLAG_PASSWORD.get(word)
        if flags:
            for flag in flags:
                segment = _mask_short_flag(segment, flag)
        elif word == "openssl":
            segment = _mask_value(_OPENSSL_PASS_RE, segment)
        elif word == "smbclient":
            segment = _mask_smb_user_password(segment)
        parts[index] = segment
    return "".join(parts)


def _mask_short_flag(segment: str, flag: str) -> str:
    escaped = re.escape(flag)
    glued = re.compile(r"(?i)(?<![\w-])(" + escaped + r")(?=[^\s])\S*")
    segment = glued.sub(r"\g<1>***", segment)
    spaced = re.compile(
        r"(?i)(?<![\w-])(" + escaped + r"\s+)(\"[^\"]*\"|'[^']*'|[^&\s;,]+)")
    return spaced.sub(_mask_flag_value, segment)


def _mask_smb_user_password(segment: str) -> str:
    """``smbclient -U user%password`` — the part after ``%`` is the secret."""
    def _sub(match: re.Match[str]) -> str:
        value = match.group(2)
        cut = value.find("%")
        if cut < 0 or cut == len(value) - 1:
            return match.group(0)
        secret = value[cut + 1:]
        closing = ""
        if secret[-1:] in "'\"" and secret[:1] not in "'\"":
            closing, secret = secret[-1], secret[:-1]
        if not _maskable_value(secret):
            return match.group(0)
        return match.group(1) + value[:cut + 1] + "***" + closing
    return _SMB_USER_RE.sub(_sub, segment)


def _mask_net_use_passwords(text: str) -> str:
    """M3: ``net use`` — every bare positional (the password slot) is masked; flags
    (``/user:…``, ``/persistent:…``), the share (``\\…``) and device letters survive."""
    parts = _SEGMENT_SPLIT_RE.split(text)
    for index in range(0, len(parts), 2):
        segment = parts[index]
        if _command_word(segment) != "net" or not _NET_USE_RE.search(segment):
            continue
        parts[index] = " ".join(
            "***" if _is_net_use_password_token(token) else token
            for token in segment.split())
    return "".join(parts)


def _is_net_use_password_token(token: str) -> bool:
    if not token or token.lower() in {"net", "use"}:
        return False
    if token[:1] in "/\\*-$<~":
        return False
    return not re.fullmatch(r"(?i)[a-z]:.*", token)


def _mask_sudo_stdin_passwords(text: str) -> str:
    """M3: ``sudo -S`` reads its password from stdin — the herestring value (``<<< …``)
    and anything echoed/printf'd into the same pipe chain are that password."""
    parts = _SEGMENT_SPLIT_RE.split(text)
    sudo_segments = {index for index in range(0, len(parts), 2)
                     if _SUDO_WORD_RE.search(parts[index])
                     and _SUDO_S_FLAG_RE.search(parts[index])}
    if not sudo_segments:
        return text
    for index in sudo_segments:
        parts[index] = _HERESTRING_VALUE_RE.sub(_mask_flag_value, parts[index])
    return _mask_echoed_passwords_before_sudo(parts, sudo_segments)


def _mask_echoed_passwords_before_sudo(parts: list, sudo_segments: set) -> str:
    chains, current = [], [0]
    for index in range(2, len(parts), 2):
        if parts[index - 1] == "|":
            current.append(index)
        else:
            chains.append(current)
            current = [index]
    chains.append(current)
    for chain in chains:
        sudo_at = [index for index in chain if index in sudo_segments]
        if not sudo_at:
            continue
        limit = min(sudo_at)
        for index in chain:
            if index < limit and _command_word(parts[index]) in _ECHO_WORDS:
                parts[index] = _mask_echo_arguments(parts[index])
    return "".join(parts)


def _mask_echo_arguments(segment: str) -> str:
    tokens = segment.split()
    masked = tokens[:1]
    for token in tokens[1:]:
        masked.append(token if not _maskable_value(token.strip("\"'")) else _mask_token(token))
    return " ".join(masked)


def _mask_login_heredoc_bodies(text: str) -> str:
    """M3: login-tool heredocs — every body line after the first (the username) answers a
    password prompt; vault reads its token on the FIRST line, so nothing is kept."""
    def _sub(match: re.Match[str]) -> str:
        lines = match.group("body").split("\n")
        keep = 0 if re.search(r"(?i)\bvault\b", match.group("head")) else 1
        body = "\n".join(lines[:keep] + ["***"] * (len(lines) - keep))
        return match.group("head") + "\n" + body
    return _LOGIN_HEREDOC_RE.sub(_sub, text)


def _mask_security_w_values(text: str) -> str:
    """M3: ``security add-*-password … -w <value>`` — the stored secret. ``find-*-password
    … -w`` (read out) carries no value and is never touched."""
    parts = _SEGMENT_SPLIT_RE.split(text)
    for index in range(0, len(parts), 2):
        segment = parts[index]
        if _command_word(segment) == "security" and _SECURITY_ADD_PW_RE.search(segment):
            parts[index] = _SECURITY_W_VALUE_RE.sub(_mask_flag_value, segment)
    return "".join(parts)


def _mask_high_entropy(text: str) -> str:
    """Line-preserving: newline structure survives so the one-line fold still renders
    heredoc bodies legibly."""
    lines = []
    for line in text.split("\n"):
        words = []
        for word in line.split():
            match = _HIGH_ENTROPY_WORD_RE.fullmatch(word)
            token = match.group(0).strip("\"'") if match else None
            if (token and len(token) >= 20 and not _GIT_SHA_RE.fullmatch(token)
                    and any(ch.isupper() for ch in token) and any(ch.islower() for ch in token)
                    and any(ch.isdigit() for ch in token)):
                words.append("***")
            else:
                words.append(word)
        lines.append(" ".join(words))
    return "\n".join(lines)


def _fold_and_bound(text: str) -> str:
    """One readable line: newlines fold to `` ；`` (heredocs stay legible), ANSI/control
    characters vanish, whitespace collapses; then markdown injection is neutralized and
    the head is kept within the bound."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _ANSI_RE.sub("", text)
    text = _CONTROL_RE.sub(" ", text)
    text = re.sub(r"\n{2,}", "\n", text).replace("\n", " ；")
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("`", "'")  # a backtick would break out of the plugin's code span
    text = text.replace("<at ", "&lt;at ")  # an unescaped Lark mention could @ a user
    text = text.replace("@all", "＠all")  # never trigger an @all ping from a command
    if len(text) > _MAX_DETAIL_CHARS:
        text = text[:_HEAD_KEEP_CHARS].rstrip() + "…"
    return text


def _still_suspicious(text: str) -> bool:
    """宁可空不可漏: after every mask, text that still carries a keyword-shaped value (a
    value that is not itself a clean mask), a substitution-fed credential flag, a residual
    keyword+value shape, or a quoted secret on the line after a keyword line is refused."""
    for match in _SUSPICIOUS_ASSIGN_RE.finditer(text):
        value = match.group(2)
        if not (value.startswith("«redacted") or re.fullmatch(r"\*{3}['\"]*", value)):
            return True
    if _SUSPICIOUS_SUBST_FLAG_RE.search(text):
        return True
    if _residual_credential_value(text):
        return True
    return _quoted_secret_after_keyword_line(text)


def _residual_credential_value(text: str) -> bool:
    """M4 backstop: a credential keyword still followed by a secret-shaped value the
    M1/M2/M3 rules could not own (flags, paths, URL parameters, stopwords and option-value
    keywords — ``ssh -o PreferredAuthentications=password`` — stay displayed)."""
    for match in _RESIDUAL_CRED_RE.finditer(text):
        value = match.group("value")
        keyword = match.group("key").lower()
        key_pos = match.start("key")
        if key_pos and match.string[key_pos - 1] in "=:":
            continue
        if value[:1] in {"*", "&", "-", "."}:
            continue  # a mask, a URL parameter, a flag name, a file name
        if value.lower() in _VALUE_STOPWORDS or value.lower() == keyword:
            continue
        return True
    return False


def _quoted_secret_after_keyword_line(text: str) -> bool:
    """M4 backstop: a quoted, ≥8-char, alphanumeric string on the line right after a
    credential-keyword line — the heredoc body shape the M3 rules exist to mask."""
    lines = text.split("\n")
    for index, line in enumerate(lines[:-1]):
        if not _KEYWORD_LINE_RE.search(line):
            continue
        for quoted in _QUOTED_SECRET_LINE_RE.findall(lines[index + 1]):
            if any(ch.isalnum() for ch in quoted):
                return True
    return False
