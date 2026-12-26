"""Feishu final-only card: ONE live JSON 2.0 interactive card per turn (v3).

Activated per deployment by ``FEISHU_FINAL_ONLY_CARD`` (default off). The gateway keeps
the chat free of every other interim surface (gateway/run_turn_final_card.py owns the
quieting and the turn's live-card controller); this module owns the delivery shape:

* While the agent works, the single card IS the live surface: a status line
  ``正在处理 · Ns``, a 正在执行 section listing the REAL command/operation text of the
  currently-running calls (single-line, gate-produced, bounded — from the recorder's
  running_details; the safe name-level label between steps and for tools whose arguments
  are not whitelisted), and the recorder's category counts compressed to one 已执行
  line. The card is created early and updated in place, throttled gateway-side. Tool
  OUTPUTS never appear on it — the details are argument-derived by construction.
* When the turn ends, the SAME message is rewritten as the final form: the final
  markdown as the only visible body, then an optional default-collapsed ``执行详情``
  panel holding bounded category-level Chinese action summaries, the most recent
  executed commands (gate-produced single lines, newest last) and the elapsed time
  (elapsed lives inside the panel only). A turn whose final leaves the card lane (oversize
  text, a refused update) sends the final fresh exactly once and closes the live card.

Every layout is safe by construction: raw tool names, arguments, outputs, commands that
never crossed the gateway's gate, reasoning and interim prose are never rendered — the
card content is built exclusively from the recorder's snapshot (category counts, static
labels, and the gated command details). The notification preview
(``config.summary.content``) is a bounded single line of the final answer only, never
panel details. The panel is omitted entirely when the turn's original settings never
permitted tool progress (tool_progress off/log, webhook, bot peer, scheduled or muted
turn: no recorder, nothing to fold).

Fail-safe: a rejected or oversized card falls back to the original plain final exactly
once (no double send); an ambiguous send outcome (network/timeout — the card may have
landed) fails the delivery so the delivery ledger redelivers the plain final instead of
re-sending here.
"""

from __future__ import annotations

import json
import logging
import sys
import types
from typing import Any, Optional

from gateway.platforms.base import SendResult

logger = logging.getLogger(__name__)

CARD_SCHEMA_VERSION = "2.0"
_PANEL_TITLE = "执行详情"
# Chinese labels for the gateway's category keys (bounded set; an unknown key renders under
# the safe generic label, never the raw key).
_CATEGORY_LABELS_ZH = {
    "terminal": "执行命令",
    "web": "检索浏览",
    "files": "读写文件",
    "feishu": "飞书操作",
    "delegate": "委派子任务",
    "other": "其他操作",
}
_FALLBACK_LABEL_ZH = _CATEGORY_LABELS_ZH["other"]
# One card body must stay well inside Feishu's card size limit; longer finals go through the
# plain chunking path, which already handles splitting.
_MAX_FINAL_TEXT_CHARS = 6000
# The serialized card (UTF-8 bytes) must stay inside Feishu's PATCH budget: JSON escaping can
# balloon a ≤6000-char text past the limit, and an over-budget PATCH is simply refused. Oversize
# builds return None — the same plain-chunking lane as the character cap.
_MAX_FINAL_CARD_BYTES = 24_000
# Feishu renders ``config.summary.content`` as the push/notification preview. It carries a
# bounded single line of the FINAL ANSWER only — never panel details, counts or elapsed —
# so nothing the user must expand to see leaks into the notification.
_MAX_SUMMARY_CHARS = 100


def final_only_card_enabled() -> bool:
    """The per-deployment opt-in (default off)."""
    from utils import env_var_enabled

    return env_var_enabled("FEISHU_FINAL_ONLY_CARD")


def format_elapsed_seconds(seconds: Any) -> str:
    """Bounded human elapsed line for the collapsed panel (Chinese)."""
    secs = int(max(0.0, float(seconds or 0.0)))
    if secs < 60:
        return f"用时 {secs} 秒"
    if secs < 3600:
        return f"用时 {secs // 60} 分 {secs % 60} 秒"
    return f"用时 {secs // 3600} 小时 {(secs % 3600) // 60} 分"


def _activity_lines(activity: Optional[dict]) -> list[str]:
    """Safe panel lines: one per category (label × count), then the most recent EXECUTED
    commands (gate-produced single lines, newest last, bounded), elapsed last. Bounded by
    the recorder's category cap and detail cap; labels come from the fixed table and the
    details from the gateway's gate — never raw tool data or outputs."""
    categories = activity.get("categories") if isinstance(activity, dict) else None
    if not isinstance(categories, dict) or not categories:
        return []
    lines = []
    for key, count in categories.items():
        label = _CATEGORY_LABELS_ZH.get(str(key), _FALLBACK_LABEL_ZH)
        try:
            amount = int(count)
        except (TypeError, ValueError):
            continue
        lines.append(f"- {label} × {amount}")
    lines.extend(f"- `{detail}`" for detail in
                 _detail_lines(activity.get("done_details"), _MAX_DONE_DETAILS))
    lines.append(f"- {format_elapsed_seconds(activity.get('elapsed_seconds') if isinstance(activity, dict) else 0)}")
    return lines


_PROGRESS_STATUS_ZH = "正在处理"
_CLOSED_STATUS_ZH = "已结束"
_RUNNING_SECTION_TITLE_ZH = "正在执行"
_DONE_SECTION_TITLE_ZH = "已执行"
_NOTHING_RUNNING_ZH = "—"
_LAST_DETAIL_PREFIX_ZH = "上一条："
# The gateway gate caps detail lines at 160 chars; the renderer re-clips defensively —
# the snapshot crosses a module boundary and must never break the card budget.
_MAX_DETAIL_CHARS = 160
_MAX_RUNNING_DETAILS = 3
_MAX_DONE_DETAILS = 8


def compact_elapsed_seconds(seconds: Any) -> str:
    """Bounded compact elapsed for the live status line (no 用时 prefix, Chinese)."""
    secs = int(max(0.0, float(seconds or 0.0)))
    if secs < 60:
        return f"{secs} 秒"
    if secs < 3600:
        return f"{secs // 60} 分 {secs % 60} 秒"
    return f"{secs // 3600} 小时 {(secs % 3600) // 60} 分"


def _detail_lines(value: Any, limit: int) -> list[str]:
    """The snapshot's detail strings, bounded: non-empty, str, ≤160 chars, at most ``limit``."""
    if not isinstance(value, list):
        return []
    lines = [str(item)[:_MAX_DETAIL_CHARS] for item in value if str(item or "")]
    return lines[:limit]


def _progress_category_summary_line(activity: Optional[dict]) -> Optional[str]:
    """The 已执行 line: every category as ``label × n`` joined with ``·`` — one line instead
    of one per category, to keep the card short. Same labels/table as the final panel;
    bounded by the recorder's category cap."""
    categories = activity.get("categories") if isinstance(activity, dict) else None
    if not isinstance(categories, dict) or not categories:
        return None
    parts = []
    for key, count in categories.items():
        label = _CATEGORY_LABELS_ZH.get(str(key), _FALLBACK_LABEL_ZH)
        try:
            amount = int(count)
        except (TypeError, ValueError):
            continue
        parts.append(f"{label} × {amount}")
    return " · ".join(parts) if parts else None


def _running_section_lines(activity: Optional[dict], *, closing: bool) -> list[str]:
    """The 正在执行 section: what the turn is executing RIGHT NOW, as the REAL single-line
    command/operation text (the recorder's ``running_details`` — gate-produced, so never an
    output, never an un-gated argument), one markdown bullet per running call. Tools whose
    arguments are not whitelisted fall back to their safe name-level label; between steps
    the last finished command keeps the section informative; with tools running none of
    which yield details and none finished, the honest — line. A turn with no tool activity
    yet (or ever) renders no section, and a closing card omits it (its turn is over)."""
    if closing or not isinstance(activity, dict):
        return []
    running_details = _detail_lines(activity.get("running_details"), _MAX_RUNNING_DETAILS)
    running = activity.get("running")
    labels = [str(label) for label in running if str(label)] if isinstance(running, list) else []
    last_detail = str(activity.get("last_detail") or "")[:_MAX_DETAIL_CHARS]
    recent = activity.get("recent")
    if not (running_details or labels or last_detail
            or (isinstance(recent, list) and any(recent))):
        return []  # no tool ever started this turn: the bare status line, as before
    lines = [f"**{_RUNNING_SECTION_TITLE_ZH}**"]
    if running_details:
        lines.extend(f"- `{detail}`" for detail in running_details)
    elif labels:
        lines.extend(f"- {label}" for label in labels)
    elif last_detail:
        lines.append(f"- {_LAST_DETAIL_PREFIX_ZH}`{last_detail}`")
    else:
        lines.append(f"- {_NOTHING_RUNNING_ZH}")
    return lines


def build_progress_card(activity: Optional[dict], *, closing: bool = False) -> dict:
    """The SAFE intermediate layout the live card shows while the turn runs (or, with
    ``closing=True``, its terminal state when the final is delivered outside the card):
    a status line (``正在处理 · Ns`` / ``已结束 · Ns``), the 正在执行 section listing the
    REAL command/operation text of the running calls (single-line, gated, redacted,
    markdown-neutralized, bounded — the user asked to see the executed command; a tool's
    OUTPUT never appears), then the 已执行 line of compressed category counts. A turn with
    no recorded activity renders the bare status line."""
    categories = activity.get("categories") if isinstance(activity, dict) else None
    if not isinstance(categories, dict):
        categories = {}
    elapsed = activity.get("elapsed_seconds") if isinstance(activity, dict) else 0
    status = _CLOSED_STATUS_ZH if closing else _PROGRESS_STATUS_ZH
    lines = [f"{status} · {compact_elapsed_seconds(elapsed)}"]
    running_lines = _running_section_lines(activity, closing=closing)
    if running_lines:
        lines.append("")
        lines.extend(running_lines)
    summary = _progress_category_summary_line(activity)
    if summary:
        lines.extend(["", f"**{_DONE_SECTION_TITLE_ZH}**", f"- {summary}"])
    return {
        "schema": CARD_SCHEMA_VERSION,
        "config": {"summary": {"content": status}},
        "body": {"elements": [{"tag": "markdown", "content": "\n".join(lines)}]},
    }


def _summary_preview(final_text: str) -> str:
    """Bounded single-line preview of the final answer (whitespace collapsed, hard-truncated)."""
    line = " ".join(str(final_text or "").split())
    if len(line) > _MAX_SUMMARY_CHARS:
        line = line[: _MAX_SUMMARY_CHARS - 1].rstrip() + "…"
    return line


def build_final_only_card(final_text: str, activity: Optional[dict]) -> Optional[dict]:
    """Static Feishu card JSON 2.0: final markdown first, then the optional collapsed
    ``执行详情`` panel. ``None`` when the text cannot be carded (empty / oversize) so the
    caller delivers the original plain final."""
    text = str(final_text or "").strip()
    if not text or len(text) > _MAX_FINAL_TEXT_CHARS:
        return None
    elements: list[dict[str, Any]] = [{"tag": "markdown", "content": text}]
    panel_lines = _activity_lines(activity)
    if panel_lines:
        elements.append({
            "tag": "collapsible_panel",
            "expanded": False,
            "header": {"title": {"tag": "plain_text", "content": _PANEL_TITLE}},
            "elements": [{"tag": "markdown", "content": "\n".join(panel_lines)}],
        })
    card = {
        "schema": CARD_SCHEMA_VERSION,
        # Notification preview: a bounded single line of the final answer ONLY — the panel
        # lines (categories, counts, elapsed) must never ride the notification.
        "config": {"summary": {"content": _summary_preview(text)}},
        "body": {"elements": elements},
    }
    if len(json.dumps(card, ensure_ascii=False).encode("utf-8")) > _MAX_FINAL_CARD_BYTES:
        return None  # over the PATCH byte budget: the plain chunking path, not a refused send
    return card


class FeishuFinalCardMixin:
    """``send_final_ledgered`` override: fold the Feishu turn-final into the live card.

    This is the one choke point every final text send already funnels through (the normal
    completion lane and the queued lane alike), so approvals, clarify, media, notices and
    interim sends — which never use it — are untouched. The delivery-ledger bracket wraps
    the card attempt exactly as the base wraps the plain send: the ledgered content stays
    the plain final, so a redelivery resends plain text, never a second card.

    Live-card seams (duck-typed by the gateway's per-turn controller, which never imports
    this module): ``create_live_progress_card`` / ``update_live_progress_card`` build and
    deliver the SAFE intermediate layout; ``update_card_content`` rewrites an interactive
    message in place — the same mechanism the final uses to turn the live card into the
    answer (``im.v1.message.patch`` with the card JSON; PUT ``update`` rejects interactive
    messages with ``[230001] invalid msg_type``, so card rewrites never carry a msg_type).
    """

    # ── live-card seams (called by gateway/run_turn_final_card.py) ──

    async def create_live_progress_card(
        self, *, chat_id: str, reply_to: Optional[str], metadata: Any, activity: Optional[dict],
    ) -> SendResult:
        """The turn's ONE card message: raw-send the safe progress layout (ONE attempt —
        a retry would mint a fresh uuid and duplicate a card the server cannot dedupe)."""
        card = build_progress_card(activity)
        try:
            response = await self._send_raw_message(
                chat_id=chat_id, msg_type="interactive",
                payload=json.dumps(card, ensure_ascii=False), reply_to=reply_to, metadata=metadata,
            )
        except Exception as exc:  # health: allow BLE001 -- the ambiguous outcome is the answer: the ledger redelivers; a raised transport error must not fail the turn
            return SendResult(success=False, error=f"live card create uncertain: {exc}")
        return self._finalize_send_result(response, "live card create failed")

    async def update_live_progress_card(
        self, *, message_id: str, activity: Optional[dict], closing: bool = False,
    ) -> SendResult:
        """Rewrite the live card in place with the current safe snapshot (``closing=True``
        renders the terminal 已结束 state for a card whose final is delivered elsewhere)."""
        return await self.update_card_content(message_id, build_progress_card(activity, closing=closing))

    def _sdk_bound_facade(self) -> types.ModuleType:
        """The module that DEFINED the running adapter class — the one whose globals
        ``_load_lark_oapi`` binds the lark SDK names into.

        The gateway loads this plugin as ``hermes_plugins.platforms__feishu.adapter``
        (plugins_loader's directory-module namespace), so a plain package import
        ``from plugins.platforms.feishu import adapter`` resolves a SECOND, SDK-unbound
        copy of this file: its request classes are still None, every card rewrite
        degrades to a SimpleNamespace and the lark client rejects it with
        ``'types.SimpleNamespace' object has no attribute 'token_types'``. The bound
        names live in the module of the class actually running, so resolve the facade
        from ``type(self).__mro__`` (the mixin and BasePlatformAdapter modules never
        define SDK names, so the walk lands on the Feishu adapter class). When nothing
        is bound anywhere (SDK unavailable, plain-import layout), fall back to the
        package-path import, whose ``_sdk_build`` yields the SimpleNamespace of the
        previous behaviour.
        """
        for klass in type(self).__mro__:
            module = sys.modules.get(klass.__module__)
            if module is not None and getattr(module, "PatchMessageRequest", None):
                return module
        from plugins.platforms.feishu import adapter as facade
        return facade

    async def update_card_content(self, message_id: str, card: dict) -> SendResult:
        """``im.v1.message.patch`` (PATCH im/v1/messages/:message_id, body is the card JSON
        only): rewrite a card message in place. Never PUT ``update`` — that lane rejects
        ``msg_type=interactive`` with ``[230001] invalid msg_type`` — so no msg_type is
        sent on a card rewrite. A transport exception is AMBIGUOUS (the update may have
        landed) and propagates — every caller owns its policy (the final lane fails the
        delivery for the ledger instead of risking a duplicate card; intermediate
        refreshes retry)."""
        if not self._client:
            return SendResult(success=False, error="Not connected")
        facade = self._sdk_bound_facade()

        body = facade._sdk_build(facade.PatchMessageRequestBody, content=json.dumps(card, ensure_ascii=False))
        request = facade._sdk_build(facade.PatchMessageRequest, message_id=message_id, request_body=body)
        response = await self._run_blocking(self._client.im.v1.message.patch, request)
        result = self._finalize_send_result(response, "card update failed")
        if result.success:
            result.message_id = message_id
        return result

    # ── final delivery ──

    async def send_final_ledgered(
        self, event: Any, session_key: str, text_content: str, metadata: Any, *,
        reply_to: Optional[str] = None, is_ephemeral_response: bool = False,
    ) -> tuple[Any, Any]:
        from gateway.platforms.base_delivery_ledger import ledger_bracket
        from hermes_cli.observability.shared_metrics_gateway import stop_reply_clock

        card = self._final_only_card_for(event, text_content, is_ephemeral_response)
        if card is None:
            # No card lane for this final (flag off, ephemeral, uncardable text): a live
            # card from this turn must not stay mid-turn forever — close it, once.
            await self._close_live_card_if_any(event)
            return await super().send_final_ledgered(
                event, session_key, text_content, metadata, reply_to=reply_to,
                is_ephemeral_response=is_ephemeral_response,
            )

        async def _send(delivery_adapter: Any, obligation_id: Optional[str]) -> SendResult:
            if obligation_id is not None:
                await self._release_turn_marker(event)
            result = await self._send_final_only_card_or_plain(
                delivery_adapter, event, card, text_content, metadata, reply_to)
            stop_reply_clock(delivery_adapter, event.source.chat_id, result)
            return result

        return await ledger_bracket(
            self, event, session_key, text_content, _send, is_ephemeral_response=is_ephemeral_response)

    def _final_only_card_for(self, event: Any, text_content: str, is_ephemeral_response: bool) -> Optional[dict]:
        """The card payload for this final, or ``None`` to keep the base plain delivery."""
        if is_ephemeral_response or not final_only_card_enabled():
            return None
        if not getattr(getattr(event, "source", None), "chat_id", None):
            return None
        activity = getattr(event, "_hermes_final_card_activity", None)
        return build_final_only_card(text_content, activity if isinstance(activity, dict) else None)

    async def _send_final_only_card_or_plain(
        self, delivery_adapter: Any, event: Any, card: dict, text_content: str,
        metadata: Any, reply_to: Optional[str],
    ) -> SendResult:
        """The turn's live card becomes the final (one in-place update); on a definitive
        rejection the live card is closed (已结束) first — never left mid-turn — then the final
        card is sent fresh — once; on a definitive rejection of THAT, the original plain final
        — once. A second entry after a delivered final is a no-op
        (``_hermes_final_card_final_done``): the answer is already on screen.

        A network/timeout outcome is ambiguous (the card may have landed): re-sending here
        would duplicate it, so the failure is returned for the delivery ledger to redeliver
        the plain final with its duplicate marker instead.
        """
        if getattr(event, "_hermes_final_card_final_done", False):
            return SendResult(success=True, error="final card already delivered")
        live_id = getattr(event, "_hermes_final_card_live_id", None)
        if live_id and not getattr(event, "_hermes_final_card_final_done", False):
            updated = await self._update_live_card_final(delivery_adapter, event, card, live_id)
            if updated is not None:
                return updated
            # The rewrite was refused (concurrency, card size, update cap): the live card must not
            # stay mid-turn forever — close it to 已结束 once, THEN degrade (fresh card / plain).
            await self._close_live_card_if_any(event)
        try:
            # ONE raw attempt — never ``_feishu_send_with_retry``: every retry mints a fresh
            # message uuid, so re-sending after an ambiguous failure would duplicate a card the
            # server cannot dedupe. An exception fails the delivery (ledger) instead.
            response = await delivery_adapter._send_raw_message(
                chat_id=event.source.chat_id, msg_type="interactive",
                payload=json.dumps(card, ensure_ascii=False), reply_to=reply_to, metadata=metadata,
            )
        except Exception as exc:  # health: allow BLE001 -- ambiguous send outcome: fail the delivery for the ledger instead of risking a duplicate card
            return SendResult(success=False, error=f"final card send uncertain: {exc}")
        card_result = delivery_adapter._finalize_send_result(response, "final card send failed")
        if getattr(card_result, "success", False):
            # The final form is on screen (fresh or updated): never send it again this turn.
            event._hermes_final_card_final_done = True
            return card_result
        # Definitive rejection (the API answered): the original final only, no double send.
        return await delivery_adapter._send_with_retry(
            chat_id=event.source.chat_id, content=text_content, reply_to=reply_to, metadata=metadata)

    async def _update_live_card_final(
        self, delivery_adapter: Any, event: Any, card: dict, live_id: str,
    ) -> Optional[SendResult]:
        """Rewrite the turn's live card as the final. ``None`` → the fresh-card fallback
        lane; an ambiguous exception fails the delivery (the ledger redelivers the plain
        final) so the card can never be duplicated here."""
        try:
            result = await delivery_adapter.update_card_content(live_id, card)
        except Exception as exc:  # health: allow BLE001 -- ambiguous update outcome: fail the delivery for the ledger instead of risking a duplicate card
            return SendResult(success=False, error=f"final card update uncertain: {exc}")
        if getattr(result, "success", False):
            event._hermes_final_card_final_done = True
            return result
        # A definitive refusal: the live card is closed by the caller before the fallback send —
        # never a second card attempt against a card that may hold the answer.
        logger.warning(
            "[Feishu] Live card final update rejected (%s); closing the live card and sending the final fresh",
            getattr(result, "error", "unknown error"))
        return None

    async def _close_live_card_if_any(self, event: Any) -> None:
        """A final leaving the card lane (flag off, ephemeral, uncardable text): close the
        turn's live card to its terminal state — exactly once, best-effort."""
        live_id = getattr(event, "_hermes_final_card_live_id", None)
        if not live_id or getattr(event, "_hermes_final_card_final_done", False):
            return
        try:
            await self.update_live_progress_card(
                message_id=live_id, activity=getattr(event, "_hermes_final_card_activity", None),
                closing=True)
        except Exception as exc:  # health: allow BLE001 -- the close is already the fallback lane; its failure only leaves the card stale, never breaks the final
            logger.debug("[Feishu] Live card close failed: %s", exc)
        # The card is terminal either way: the plain final may follow, nothing else may write it.
        event._hermes_final_card_final_done = True
