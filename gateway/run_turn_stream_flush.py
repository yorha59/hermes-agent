"""The turn cleanup's bounded flush of the stream-consumer task.

Split out of ``gateway/run_turn.py`` (round 2c-1) to offset that file's line ratchet; the
turn flow calls it through the imported name (it was a ``@staticmethod`` nobody patched or
referenced off the class — verified by grep before the move).
"""

from __future__ import annotations

import asyncio
from contextlib import suppress


async def _await_stream_task(stream_task) -> None:
    """Give the stream consumer task 5s to flush, then cancel it."""
    try:
        await asyncio.wait_for(stream_task, timeout=5.0)
    except (TimeoutError, asyncio.CancelledError):
        stream_task.cancel()
        with suppress(asyncio.CancelledError):
            await stream_task
