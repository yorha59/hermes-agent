"""The live-session record ``LiveSession`` owned by ``SessionAuthority``.

Split out of ``gateway/session_authority.py``. One row per session the authority has brought up:
its source and route, drain task, event stream, pending controls, the FIFO claim gate, and the
per-session state the edge modules read (queue holds, shown replies, a cold /refine review's run
token, control publish tickets). Constructed by the authority's schedule/attach paths;
``gateway.session_authority`` imports it back, so every existing
``from gateway.session_authority import LiveSession`` keeps the same object.
"""

from __future__ import annotations

import asyncio
import collections
import collections.abc
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

from gateway.session_events import SessionEvents
from gateway.session_pending_controls import PendingControls


@dataclass
class LiveSession:
    source: object
    route: str
    task: asyncio.Task | None = None
    subscribers: dict = field(default_factory=dict)
    on_viewer: collections.abc.Callable[[], None] | None = None  # called when a viewer joins (``cron.session_events``: a scheduled run starts publishing)
    event_stream: SessionEvents = field(default_factory=SessionEvents)
    cancelled_requests: collections.OrderedDict = field(default_factory=collections.OrderedDict)
    controls: PendingControls = field(init=False)
    # The messaging ingress tells the platform user about a pause (unknown head, preflight
    # refusal) once, then at most every few minutes (session_ingress.pause_notice), not per
    # message; the drain clears it when the FIFO moves again. None: not told this episode.
    pause_notified_at: float | None = None
    pause_notified = property(lambda self: self.pause_notified_at is not None, lambda self, told: setattr(
        self, 'pause_notified_at', time.monotonic() if told else None))
    # Failed-delegation wakes run in a row with no viewer (session_completion_notes.UNATTENDED_WAKE_LIMIT).
    unattended_wakes: int = 0
    mutation_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Held by the FIFO claim and by compress across its summarization (LOCAL compress runs outside
    # ``mutation_lock`` so admissions are not parked behind an LLM call; messaging /compress holds
    # ``mutation_lock`` because its transcript write cannot be rolled back): no turn is claimed
    # under a compression that is still preparing its replacement transcript.
    claim_gate: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Set by ``_schedule`` while a drain is alive. The claim commits off-loop, so input admitted
    # after its transaction read the FIFO would otherwise be stranded by a drain that exits idle.
    rescan: bool = False
    # admission id -> its started claim, from the moment the settlement worker starts the terminal
    # write until the completion frame is published. The write runs outside ``event_stream.lock``
    # (a contended SQLite writer must not stall loop-side lock takers); readers holding that lock
    # still see the claim as started, so no snapshot shows a terminal row without its completion.
    settling: dict = field(default_factory=dict)
    # admission_id -> (terminal-looking row, stored result) of a reply a full disk ended unsaved: its
    # claim is still started, but receipt and pending readers see the turn its viewers saw end
    # (``session_settlement_recovery._settle_when_space_returns``) until the settlement commits.
    shown: dict = field(default_factory=dict)
    # The old owner cannot deliver controls after handing this claim to its successor.
    handed_off_generation: int | None = None
    # The last claim, and its generation once a stop sent it back to the queue (gateway/session_claim_return.py).
    claim: object = None
    returned_generation: int | None = None
    return_task: object = None  # that return's write
    # ``(revision key, payload)`` of the last ``session.context_breakdown``: Desktop re-polls it on
    # every idle mount and reconnect, and a rebuild walks the whole stored transcript (#140667).
    context_breakdown: tuple | None = None
    # The compacted size an off-turn compaction published (``session_usage.publish_compacted_context``):
    # what ``session.stats`` / a resume snapshot answers until an agent measures the session again.
    compacted_context: dict | None = None
    reask_pick: bool = False  # a viewer attached while a guarded deferred pick awaits consent: ask at the next boundary
    local_pick: tuple | None = None  # ``(payload, error)`` that stops turns (session_deferred_pick._hold_for_local)
    # (principal, effort) of a ``/reasoning`` command that arrived while a turn ran: applied in memory at
    # once, committed to the policy at the next boundary (gateway/session_setting_commands.py).
    pending_reasoning: tuple | None = None
    # Folder a ``desktop_project`` tool call moved this chat to mid-turn: committed as its ``workspace``
    # mutation at the next boundary (gateway/local_desktop_ui.py, session_mutation_policy.py).
    pending_workspace: str | None = None
    # The background-review guard of a cold ``/refine`` (gateway/session_refine.py): its side agent is
    # per call, so the run token lives here; a second /refine joins it and the next turn cancels it.
    review: SimpleNamespace = field(default_factory=SimpleNamespace)
    # Revision of the last ``session.control.update`` (gateway/session_control_actions.publish): a tool
    # completion republishes only when a tool actually moved the goal/loop/heartbeat state.
    control_revision: str = ""
    # Tickets ordering control publishes whose snapshot is read off the loop: the last one scheduled
    # wins, so a slow read cannot land over a newer state (gateway/session_control_actions.publish).
    control_seq: int = 0
    control_published_seq: int = 0
    # The same for ``session.info`` pending publishes (``SessionAuthority._publish_pending``).
    pending_ticket: int = 0
    pending_published: int = 0
    pending_retry_scheduled: bool = False
    pending_retry_dirty: bool = False
    pending_retry_pending: bool = False
    pending_retry_local_info: bool = False
    pending_retry_timer: object = None
    pending_retry_task: object = None
    # ``(execution stamp,)`` the last viewer close completed at: a drain alive then retires the closed
    # conversation at its idle exit unless a turn claimed since (gateway/session_retirement.py).
    closed_stamp: tuple | None = None
    # A conversation retirement let go that an RPC brought back: its re-retirement check
    # (``session_retirement.touch_restored``), pushed back by each authorize.
    retire_timer: object = None
    # Last-viewer detaches between losing their subscriber and recording the close (``detach``).
    detaching: int = 0
    parked: set = field(default_factory=set)  # subscriptions an archive parked (session_viewer_close.park_viewers)
    viewer_revision: int = 0  # an attach invalidates startup's prepared close, even after a live handoff
    # Set while a plugin's turn waits for the session's background work (run_plugin_injection
    # ``admission_turn_scope``): a person's input queued behind it sets it and ends that wait.
    background_wait: threading.Event | None = None
    # This owner's view of the request ids a person's Stop held (``session_queue_hold``, stored with the
    # admissions): no head among them is claimed until a Resume or new input; ``hold_version`` counts lifts and reads,
    # ``hold_stops`` the Stops (a release begun before one never lifts it), ``hold_successors`` in-flight admissions.
    held_requests: set = field(default_factory=set)
    hold_version: int = 0
    hold_stops: int = 0
    hold_successors: dict = field(default_factory=dict)

    def __post_init__(self):
        self.controls = PendingControls(self.event_stream)

    @property
    def detached(self):
        """A messaging conversation its chat moved past (``name_lane``): its turns and Stop act on
        it alone, on its own key, and reach its app viewers only (gateway/session_detached.py)."""
        from gateway.session_detached import detached_route_of
        return detached_route_of(self.source) is not None
