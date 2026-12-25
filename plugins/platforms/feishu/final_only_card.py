"""Feishu final-only card: the turn's single static JSON 2.0 interactive send.

Activated per deployment by ``FEISHU_FINAL_ONLY_CARD`` (default off). The gateway already
kept the chat silent for the whole turn (gateway/run_turn_final_card.py); this module owns
the delivery shape: the final markdown as the only visible body, then an optional
default-collapsed ``执行详情`` panel holding bounded category-level Chinese action
summaries and the elapsed time (elapsed lives inside the panel only). Raw tool names,
arguments, outputs, commands, reasoning and interim prose never appear anywhere — the
panel content is built exclusively from the gateway's category counts. The notification
preview (``config.summary.content``) is a bounded single line of the final answer only,
never panel details. The panel is omitted entirely when the turn's original settings
never permitted tool progress (tool_progress off/log, webhook, bot peer, scheduled or
muted turn: no recorder, nothing to fold).

Fail-safe: a rejected or oversized card falls back to the original plain final exactly
once (no double send); an ambiguous send outcome (network/timeout — the card may have
landed) fails the delivery so the delivery ledger redelivers the plain final instead of
re-sending here.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from gateway.platforms.base import SendResult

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
    """Safe panel lines: one per category (label × count), elapsed last. Bounded by the
    recorder's category cap; labels come from the fixed table, never the raw tool data."""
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
    lines.append(f"- {format_elapsed_seconds(activity.get('elapsed_seconds') if isinstance(activity, dict) else 0)}")
    return lines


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
    return {
        "schema": CARD_SCHEMA_VERSION,
        # Notification preview: a bounded single line of the final answer ONLY — the panel
        # lines (categories, counts, elapsed) must never ride the notification.
        "config": {"summary": {"content": _summary_preview(text)}},
        "body": {"elements": elements},
    }


class FeishuFinalCardMixin:
    """``send_final_ledgered`` override: fold the Feishu turn-final into the static card.

    This is the one choke point every final text send already funnels through (the normal
    completion lane and the queued lane alike), so approvals, clarify, media, notices and
    interim sends — which never use it — are untouched. The delivery-ledger bracket wraps
    the card attempt exactly as the base wraps the plain send: the ledgered content stays
    the plain final, so a redelivery resends plain text, never a second card.
    """

    async def send_final_ledgered(
        self, event: Any, session_key: str, text_content: str, metadata: Any, *,
        reply_to: Optional[str] = None, is_ephemeral_response: bool = False,
    ) -> tuple[Any, Any]:
        from gateway.platforms.base_delivery_ledger import ledger_bracket
        from hermes_cli.observability.shared_metrics_gateway import stop_reply_clock

        card = self._final_only_card_for(event, text_content, is_ephemeral_response)
        if card is None:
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
        """One card attempt; on a definitive rejection, the original plain final — once.

        A network/timeout outcome is ambiguous (the card may have landed): re-sending here
        would duplicate it, so the failure is returned for the delivery ledger to redeliver
        the plain final with its duplicate marker instead.
        """
        try:
            # ONE raw attempt — never ``_feishu_send_with_retry``: every retry mints a fresh
            # message uuid, so re-sending after an ambiguous failure would duplicate a card the
            # server cannot dedupe. An exception fails the delivery (ledger) instead.
            response = await delivery_adapter._send_raw_message(
                chat_id=event.source.chat_id, msg_type="interactive",
                payload=json.dumps(card, ensure_ascii=False), reply_to=reply_to, metadata=metadata,
            )
        except Exception as exc:
            return SendResult(success=False, error=f"final card send uncertain: {exc}")
        card_result = delivery_adapter._finalize_send_result(response, "final card send failed")
        if getattr(card_result, "success", False):
            return card_result
        # Definitive rejection (the API answered): the original final only, no double send.
        return await delivery_adapter._send_with_retry(
            chat_id=event.source.chat_id, content=text_content, reply_to=reply_to, metadata=metadata)
