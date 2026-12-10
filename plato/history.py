"""A channel's own history: what happened in it, in order.

Each channel keeps the record it needs to give the agent context and to show a
UI: the chat transcript, a comment thread, a ticket's activity. It is one JSON
lines file per channel in the workspace, appended to and never rewritten.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from plato.inbox import Event


class History:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._events: list[Event] = []
        if self.path.exists():
            for ln in self.path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    self._events.append(Event.from_dict(json.loads(ln)))

    def append(self, event: Event) -> Event:
        with self._lock:
            event.seq = (self._events[-1].seq if self._events else 0) + 1
            self._events.append(event)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event.to_dict()) + "\n")
            return event

    def get(self, event_id: str) -> Event:
        with self._lock:
            for ev in reversed(self._events):
                if ev.event_id == event_id:
                    return ev
        raise KeyError(event_id)

    def all(self, artifact_id: str | None = None, surfaces: tuple[str, ...] | None = None) -> list[Event]:
        with self._lock:
            return [e for e in self._events
                    if (artifact_id is None or e.artifact_id == artifact_id)
                    and (surfaces is None or e.surface in surfaces)]

    def recent(self, artifact_id: str, limit: int = 20, surfaces: tuple[str, ...] | None = None,
               exclude: set[str] | None = None) -> list[Event]:
        """The last `limit` events on one artifact, oldest first."""
        events = [e for e in self.all(artifact_id, surfaces) if not exclude or e.event_id not in exclude]
        return events[-limit:] if limit else []

    def count(self, artifact_id: str, surfaces: tuple[str, ...] | None = None,
              exclude: set[str] | None = None) -> int:
        return len([e for e in self.all(artifact_id, surfaces) if not exclude or e.event_id not in exclude])

    def after(self, seq: int) -> list[Event]:
        """Everything after `seq`, for UIs that poll."""
        with self._lock:
            return [e for e in self._events if e.seq > seq]

    @property
    def last_seq(self) -> int:
        with self._lock:
            return self._events[-1].seq if self._events else 0
