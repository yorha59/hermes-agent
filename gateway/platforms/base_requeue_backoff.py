"""Re-dispatch back-off for a queued follow-up the handler immediately re-queued.

Extracted from ``BasePlatformAdapter._requeue_backoff_delay`` (the file-lines ratchet:
platforms/base.py may only go down). The adapter state it reads (``_requeue_counts``,
``name``) arrives as arguments; behaviour is byte-for-byte the moved method's.
"""
import logging

from agent.retry_utils import jittered_backoff

logger = logging.getLogger(__name__)

_INITIAL_SECONDS = 0.25
# Kept at 1s: nothing wakes the back-off sleep, so a genuine message merged into the slot
# meanwhile waits out the remainder; 1 dispatch/s is still ~250x below the unbounded loop.
_MAX_SECONDS = 1.0


def requeue_backoff_delay(adapter, session_key: str, pending_event, dispatched_event) -> float:
    """Delay before re-dispatching the queued follow-up.

    Only the event this task just dispatched coming straight back backs off: the same
    ``message_id``, or for an id-less event the same ``timestamp`` (rewrite-hook
    ``dataclasses.replace`` copies keep both; a genuine new message gets a fresh timestamp).
    The handler put it back because the session is busy elsewhere, and re-dispatching it at
    once hot-loops for the whole busy window (#123229). Any other follow-up resets the counter
    and runs immediately. The first bounce stays immediate (restart auto-resume relies on one
    self-bounce), then back off exponentially to a cap. Defers, never drops."""
    # The identical object always matches too: its id equals itself, and when empty the
    # timestamp comparison does.
    same = (pending_event.message_id == dispatched_event.message_id
            and (bool(pending_event.message_id)
                 or pending_event.timestamp == dispatched_event.timestamp))
    if not same:
        adapter._requeue_counts.pop(session_key, None)
        return 0.0
    attempts = adapter._requeue_counts.get(session_key, 0)
    adapter._requeue_counts[session_key] = attempts + 1
    if attempts == 0:
        return 0.0
    delay = jittered_backoff(attempts, base_delay=_INITIAL_SECONDS,
                             max_delay=_MAX_SECONDS, jitter_ratio=0.0)
    (logger.info if attempts == 1 else logger.debug)(
        "[%s] Handler re-queued a pending event for %s again (session busy elsewhere); "
        "backing off %.2fs", adapter.name, session_key, delay)
    return delay
