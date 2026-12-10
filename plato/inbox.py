"""Events and the agent's inbox.

An **event** is something that happened that the agent might care about: a chat
message, a comment, a ticket being assigned. A channel creates it and hands it
to the agent; the gate (`should_respond`) decides on the spot whether it is worth
a wake. If it is, the event goes into the **inbox**, a small file in the
workspace that survives restarts. A wake takes items out; if the wake fails
before acting on them, they go back in.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ACTOR_TYPES = frozenset({"human", "agent", "system"})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Event:
    surface: str            # what kind of event: "chat", "comment", "reaction", "status"…
    artifact_id: str        # what it's about: "thread:agent", "file:plan.md", "ticket:T-3"…
    artifact_type: str      # the kind of thing, which picks the channel that answers: "thread", "ticket"…
    actor_type: str         # "human" | "agent" | "system"
    actor_id: str
    text: str = ""
    op: str | None = None   # a sub-kind, e.g. a status change "assigned" or a reaction's emoji
    parent_id: str | None = None
    payload: dict = field(default_factory=dict)
    visibility: str = "all"
    event_id: str = field(default_factory=lambda: "e" + uuid.uuid4().hex[:10])
    created_at: str = field(default_factory=_now)
    seq: int = 0            # position in its channel's history (for UIs that poll)
    # Filled in by the gate when the event is delivered to the inbox:
    reply_surface: str | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.actor_type not in ACTOR_TYPES:
            raise ValueError(f"actor_type must be one of {sorted(ACTOR_TYPES)}, not {self.actor_type!r}")
        if not self.surface or not isinstance(self.surface, str):
            raise ValueError("surface must be a non-empty string, e.g. 'chat', 'comment', 'status'")

    def as_gate_input(self) -> dict:
        return {"surface": self.surface, "actor_type": self.actor_type, "actor_id": self.actor_id,
                "op": self.op, "visibility": self.visibility, "payload": self.payload}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Event:
        return cls(**d)


class Inbox:
    """Pending events, persisted as JSON lines in the workspace."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)
        self._changed = threading.Condition(threading.RLock())
        self.version = 0  # bumped on every add, so a sleeper knows something arrived

    def _load(self) -> list[Event]:
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [Event.from_dict(json.loads(ln)) for ln in lines if ln.strip()]

    def _save(self, events: list[Event]) -> None:
        self.path.write_text("".join(json.dumps(e.to_dict()) + "\n" for e in events), encoding="utf-8")

    def add(self, event: Event) -> None:
        with self._changed:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event.to_dict()) + "\n")
            self.version += 1
            self._changed.notify_all()

    def pending(self) -> list[Event]:
        with self._changed:
            return self._load()

    def take(self, event_ids: set[str]) -> list[Event]:
        """Remove exactly these items and return them; anything that arrived
        after they were shown stays in the inbox."""
        with self._changed:
            items = self._load()
            self._save([e for e in items if e.event_id not in event_ids])
            return [e for e in items if e.event_id in event_ids]

    def put_back(self, events: list[Event]) -> None:
        """Return taken items to the front of the inbox (e.g. a wake failed)."""
        if not events:
            return
        with self._changed:
            self._save(events + self._load())
            self.version += 1
            self._changed.notify_all()

    def wait(self, seen_version: int, timeout: float | None = None) -> bool:
        """Block until something is added after `seen_version`, or the timeout."""
        with self._changed:
            return self._changed.wait_for(lambda: self.version != seen_version, timeout)
