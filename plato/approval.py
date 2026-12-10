"""Approval: a person's OK before a tool runs.

A tool marked `approval="ask"` doesn't run when the agent calls it. Instead:

1. The call is **held**: recorded in `approvals.json` in the workspace, with
   its arguments, and the agent is told it's waiting. The agent doesn't block
   (it's dormant between wakes); it carries on or stops.
2. The person is **asked through a channel**: the one the current work came in
   through if it can ask, otherwise any that can (chat can). A UI, the CLI or
   your own code then calls `agent.decide(id, approve=...)`.
3. The **decision comes back as an event** in the inbox. If approved, the
   harness has already run the call and the event carries its result; if
   rejected, it carries the person's note. Either wakes the agent, which
   answers where the request was asked.

Arguments must be JSON-serializable, so a held call survives a restart and can
still be decided afterwards.

What approval does and doesn't protect: it holds calls made **through tools**.
The agent writes Python, and the executor is not a sandbox, so code could do
the same thing another way (open a file directly, say). Approval is a real
control for actions whose credentials live in your tool, not in the agent's
reach: sending email, posting to an API, an MCP server's write tools.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def render_call(tool: str, args: list, kwargs: dict, limit: int = 300) -> str:
    parts = [repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()]
    text = f"{tool}({', '.join(parts)})"
    return text if len(text) <= limit else text[:limit - 1] + "…)"


@dataclass
class Approval:
    id: str
    tool: str
    args: list
    kwargs: dict
    channel: str | None        # where the person was asked (None: no channel could ask)
    status: str = "pending"     # pending | approved | rejected
    requested_at: str = ""
    decided_at: str = ""
    decided_by: str = ""
    note: str = ""
    result: str = ""

    @property
    def call(self) -> str:
        return render_call(self.tool, self.args, self.kwargs)

    def render(self) -> str:
        asked = f"asked in {self.channel}" if self.channel else "nobody could be asked"
        at = datetime.fromisoformat(self.requested_at).strftime("%a %H:%M") if self.requested_at else ""
        return f"{self.id}  {self.call}  ({asked}, {at})"


class NotPending(ValueError):
    pass


class Approvals:
    """Held calls and their decisions, persisted as JSON."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()

    def _load(self) -> list[Approval]:
        if not self.path.exists():
            return []
        return [Approval(**d) for d in json.loads(self.path.read_text(encoding="utf-8") or "[]")]

    def _save(self, items: list[Approval]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(a) for a in items], indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def hold(self, tool: str, args: list, kwargs: dict) -> Approval:
        try:
            json.dumps([args, kwargs])
        except TypeError as e:
            raise TypeError(f"{tool} needs approval, so its arguments must be plain data "
                            f"(str, numbers, lists, dicts): {e}") from None
        a = Approval("a-" + uuid.uuid4().hex[:6], tool, list(args), dict(kwargs), None, requested_at=_now())
        with self._lock:
            self._save(self._load() + [a])
        return a

    def update(self, approval: Approval) -> None:
        with self._lock:
            self._save([approval if a.id == approval.id else a for a in self._load()])

    def get(self, approval_id: str) -> Approval:
        for a in self._load():
            if a.id == approval_id:
                return a
        raise KeyError(f"no approval {approval_id!r}")

    def all(self) -> list[Approval]:
        with self._lock:
            return self._load()

    def pending(self) -> list[Approval]:
        return [a for a in self.all() if a.status == "pending"]

    def settle(self, approval_id: str, approve: bool, by: str, note: str = "") -> Approval:
        """Mark a pending approval decided (exactly once) and return it."""
        with self._lock:
            a = self.get(approval_id)
            if a.status != "pending":
                raise NotPending(f"{approval_id} was already {a.status}")
            a.status = "approved" if approve else "rejected"
            a.decided_at, a.decided_by, a.note = _now(), by, " ".join(str(note).split())
            self.update(a)
            return a

    def render_pending(self) -> str:
        return "\n".join(a.render() for a in self.pending())
