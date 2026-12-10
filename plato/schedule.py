"""Schedules: things the agent should do later, once or on repeat.

A schedule is a note plus a time. When it comes due, the note is delivered to
the agent's inbox like any other event, so the gate's routing, the todo list
and the guards all apply unchanged. The agent sets schedules with its
`schedule()` tool ("remind me Friday", "check the build every hour"); your code
sets them with `agent.schedule(...)` (a heartbeat, a daily digest).

Schedules live in `schedules.json` in the workspace, so they survive restarts.
One that came due while nothing was running fires once when the agent next
runs; a repeating one then moves on to its next future time, so a long outage
never produces a burst of catch-up wakes.

Times are local. `when` takes:

    "in 20m" · "in 2h" · "in 1d" · "in 1h30m"    relative to now
    "09:00"                                      the next 09:00 (today or tomorrow)
    "tomorrow 09:00"                             tomorrow at 09:00
    "2026-12-24 18:00" · "2026-12-24"            a date (and time), ISO style
    a datetime                                   naive = local time

`every` takes "30m", "2h", "1d", "1w" (or seconds as an int); at least a minute.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
_SPAN = re.compile(r"^(?:\d+\s*[smhdw]\s*)+$")
_PART = re.compile(r"(\d+)\s*([smhdw])")
_CLOCK = re.compile(r"^(\d{1,2}):(\d{2})$")
MIN_EVERY = 60


def _now() -> datetime:
    return datetime.now().astimezone()


def _local(dt: datetime) -> datetime:
    return dt.astimezone() if dt.tzinfo else dt.replace(tzinfo=_now().tzinfo)


def parse_span(text: str | int | float) -> int:
    """"1h30m" → 5400 seconds. An int or float is taken as seconds."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return int(text)
    s = str(text).strip().lower().replace(" ", "")
    if not _SPAN.match(s):
        raise ValueError(f"can't read {text!r} as a duration; use e.g. '30m', '2h', '1d', '1h30m'")
    return sum(int(n) * _UNITS[u] for n, u in _PART.findall(s))


def parse_when(when: str | datetime, now: datetime | None = None) -> datetime:
    """Turn `when` into a local, timezone-aware time (see the module docs)."""
    now = now or _now()
    if isinstance(when, datetime):
        return _local(when)
    s = " ".join(str(when).strip().lower().split())
    if s.startswith("in "):
        return now + timedelta(seconds=parse_span(s[3:]))
    day = now
    if s.startswith("tomorrow"):
        day, s = now + timedelta(days=1), s[len("tomorrow"):].strip() or "09:00"
    m = _CLOCK.match(s)
    if m:
        hour, minute = int(m.group(1)), int(m.group(2))
        if hour > 23 or minute > 59:
            raise ValueError(f"{when!r} is not a time of day; use e.g. 09:00 or 18:30")
        at = day.replace(hour=hour, minute=minute, second=0, microsecond=0)
        return at + timedelta(days=1) if at <= now and day is now else at
    try:
        return _local(datetime.fromisoformat(s.replace("t", " ")))
    except ValueError:
        raise ValueError(
            f"can't read {when!r} as a time; use e.g. 'in 2h', '09:00', 'tomorrow 09:00' "
            "or '2026-12-24 18:00'") from None


def _span_text(seconds: int) -> str:
    for unit in ("w", "d", "h", "m"):
        if seconds % _UNITS[unit] == 0:
            return f"{seconds // _UNITS[unit]}{unit}"
    return f"{seconds}s"


@dataclass
class Schedule:
    id: str
    note: str
    due: str                  # ISO time, local with offset
    every: int | None = None  # seconds between repeats; None = once
    answer: str | None = None  # the channel that answers it; None = the default
    by: str = "agent"         # who set it: "agent" (its tool) or "code"

    @property
    def due_at(self) -> datetime:
        return datetime.fromisoformat(self.due)

    def render(self) -> str:
        when = self.due_at.astimezone().strftime("%a %Y-%m-%d %H:%M")
        repeat = f", every {_span_text(self.every)}" if self.every else ""
        return f"{self.id}  {when}{repeat}  {self.note}"


class Schedules:
    """The workspace's schedules, persisted as JSON."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()

    def _load(self) -> list[Schedule]:
        if not self.path.exists():
            return []
        return [Schedule(**d) for d in json.loads(self.path.read_text(encoding="utf-8") or "[]")]

    def _save(self, items: list[Schedule]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(s) for s in items], indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def add(self, when: str | datetime, note: str, every: str | int | None = None,
            answer: str | None = None, by: str = "agent", now: datetime | None = None) -> Schedule:
        note = " ".join(str(note).split())
        if not note:
            raise ValueError("a schedule needs a note saying what to do when it comes due")
        period = parse_span(every) if every is not None else None
        if period is not None and period < MIN_EVERY:
            raise ValueError(f"every={every!r} is too often; the shortest repeat is 1m")
        due = parse_when(when, now)
        sched = Schedule("s-" + uuid.uuid4().hex[:6], note, due.isoformat(timespec="seconds"),
                         period, answer, by)
        with self._lock:
            self._save(self._load() + [sched])
        return sched

    def all(self) -> list[Schedule]:
        with self._lock:
            return sorted(self._load(), key=lambda s: s.due_at)

    def get(self, schedule_id: str) -> Schedule | None:
        return next((s for s in self.all() if s.id == schedule_id), None)

    def cancel(self, schedule_id: str) -> bool:
        with self._lock:
            items = self._load()
            keep = [s for s in items if s.id != schedule_id]
            if len(keep) == len(items):
                return False
            self._save(keep)
            return True

    def next_due(self) -> datetime | None:
        items = self.all()
        return items[0].due_at if items else None

    def pop_due(self, now: datetime | None = None) -> list[tuple[Schedule, datetime]]:
        """Take every schedule that is due: a one-off is removed, a repeating one
        moves to its next time after `now`. Returns (schedule, when it was due)."""
        now = now or _now()
        fired: list[tuple[Schedule, datetime]] = []
        with self._lock:
            items, keep = self._load(), []
            for s in items:
                due = s.due_at
                if due > now:
                    keep.append(s)
                    continue
                fired.append((s, due))
                if s.every:
                    missed = int((now - due).total_seconds() // s.every) + 1
                    s.due = (due + timedelta(seconds=missed * s.every)).isoformat(timespec="seconds")
                    keep.append(s)
            if fired:
                self._save(keep)
        return fired

    def render(self, limit: int = 10) -> str:
        items = self.all()
        lines = [s.render() for s in items[:limit]]
        if len(items) > limit:
            lines.append(f"… and {len(items) - limit} more (list_schedules())")
        return "\n".join(lines)
