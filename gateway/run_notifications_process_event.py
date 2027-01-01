"""Process-registry event interpretation for watch/completion notifications.

Split out of ``gateway/run_notifications.py`` (itself split out of ``gateway/run.py``). These
module-level helpers read one raw process-registry event (a completion, a watch match, a liveness
tick) and answer what its synthetic notification needs: which session it wakes
(``_raw_process_event_session_id``), the turn origin that wake carries (``_process_event_turn_origin``)
and the metadata the synthetic event ships (``_watch_notification_metadata``: routing pins, proof
ids, automation identities, the local async-result card). The origin module imports them back,
so every existing ``gateway.run_notifications`` reference keeps resolving to these definitions.
"""

from __future__ import annotations

from typing import Any

from gateway.config import Platform
from gateway.run_notifications_ownership import _local_completion_card


def _raw_process_event_session_id(evt: dict) -> str:
    """Recognize API routes, not malformed structured or partial messaging routes."""
    session_key = str(evt.get("session_key") or "").strip()
    platform = str(evt.get("platform") or "").strip().lower()
    if session_key.startswith("agent:") or platform not in {"", "api_server"}:
        return ""
    if not platform and any(evt.get(field) for field in ("chat_id", "chat_type", "thread_id")):
        return ""
    return str(evt.get("origin_session_id") or session_key or "").strip()


def _process_event_turn_origin(evt: dict) -> str:
    """The ``turn_origin()`` of the turn a process-registry event wakes: an async delegation's result,
    or a background process's own notice (completion, watch match, liveness tick)."""
    return "delegation_result" if str(evt.get("type") or "").startswith("async_delegation") else "process_notification"


def _watch_notification_metadata(evt: dict, source) -> dict[str, Any]:
    """Synthetic-event metadata for a watch/completion notification: routing pins, proof ids,
    automation identities, and the local async-result card."""
    metadata: dict[str, Any] = {"notification_origin": "process_registry_synthetic"}
    session_key = str(evt.get("session_key") or "").strip()
    from agent.notification_presentation import diagnostic_process_event
    if diagnostic_process_event(evt):
        metadata["notification_category"] = "diagnostic"
    if session_key.startswith("agent:"):
        metadata["gateway_session_key"] = session_key
    parent_session_id = str(evt.get("parent_session_id") or "").strip()
    if parent_session_id:
        metadata["gateway_session_id"] = parent_session_id
    if evt.get('_automation_identities'):
        metadata['automation_identities'] = evt['_automation_identities']
    if source.platform == Platform.LOCAL:
        # A local completion persists as the async-result card the in-process TUI wrote, and a tick
        # carries its CLI receipt; messaging rows stay internal_notification, as on main.
        metadata.update(_local_completion_card(evt))
        from agent.completion_notices.rendering import completion_resumes_parent, delegation_wakes_parent
        if delegation_wakes_parent(evt):
            metadata["completion_wakes_parent"] = True
        if completion_resumes_parent(evt) and "notification_category" not in metadata:
            metadata["completion_resumes_parent"] = True
    proven_session_id = str(evt.get("proven_session_id") or "").strip()
    if proven_session_id:
        metadata["gateway_proven_session_id"] = proven_session_id
    metadata.update({"requester_user_id" if key == "user_id" else key: value for key in ("user_id", "private_to", "borrowed_sender")
                     if (value := str(evt.get(key) or "").strip())})
    if completion_ids := evt.get("completion_ids"):
        metadata["gateway_completion_ids"] = list(completion_ids)
    return metadata
