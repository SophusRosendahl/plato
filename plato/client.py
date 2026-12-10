"""A small Python client for `plato serve` (see plato/server.py). Standard library only.

    from plato.client import PlatoClient

    c = PlatoClient("http://127.0.0.1:8765", token="…")
    c.chat("Plan the offsite")
    for event in c.stream():               # everything the agent does, live
        if event["kind"] == "channel_reply":
            print(event["text"])
        if event["kind"] == "end":
            break
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from urllib.parse import quote


class PlatoError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"{status}: {message}")
        self.status, self.message = status, message


class PlatoClient:
    def __init__(self, url: str, token: str | None = None, timeout: float = 30.0) -> None:
        self.url, self.token, self.timeout = url.rstrip("/"), token, timeout

    def _request(self, method: str, path: str, body: dict | None = None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            try:
                message = json.loads(e.read()).get("error", e.reason)
            except (json.JSONDecodeError, AttributeError):
                message = str(e.reason)
            raise PlatoError(e.code, message) from None

    # ── talking to the agent ─────────────────────────────────────────────
    def health(self) -> dict:
        return self._request("GET", "/health")

    def chat(self, text: str, author: str | None = None, reply_to: str | None = None) -> dict:
        """Send a chat message. Returns the event and whether it woke the agent."""
        return self._request("POST", "/chat", {"text": text, "author": author, "reply_to": reply_to})

    def event(self, channel: str, artifact_id: str, artifact_type: str, surface: str, text: str = "",
              **fields) -> dict:
        """Something happened in a channel (op=, actor_id=, actor_type=, parent_id=, payload=)."""
        body = {"artifact_id": artifact_id, "artifact_type": artifact_type, "surface": surface,
                "text": text, **fields}
        return self._request("POST", f"/channels/{quote(channel)}/events", body)

    def history(self, channel: str = "chat", after: int = 0) -> list[dict]:
        return self._request("GET", f"/channels/{quote(channel)}/history?after={after}")

    # ── state ────────────────────────────────────────────────────────────
    def inbox(self) -> list[dict]:
        return self._request("GET", "/inbox")

    def todos(self) -> list[dict]:
        return self._request("GET", "/todos")

    def usage(self) -> dict:
        return self._request("GET", "/usage")

    def schedules(self) -> list[dict]:
        return self._request("GET", "/schedules")

    def schedule(self, when: str, note: str, every: str | None = None, answer: str | None = None) -> dict:
        return self._request("POST", "/schedules", {"when": when, "note": note, "every": every, "answer": answer})

    def cancel_schedule(self, schedule_id: str) -> dict:
        return self._request("DELETE", f"/schedules/{quote(schedule_id)}")

    def approvals(self) -> list[dict]:
        return self._request("GET", "/approvals")

    def decide(self, approval_id: str, approve: bool, note: str = "", by: str | None = None) -> dict:
        return self._request("POST", f"/approvals/{quote(approval_id)}", {"approve": approve, "note": note, "by": by})

    # ── live ─────────────────────────────────────────────────────────────
    def stream(self, timeout: float | None = 60.0) -> Iterator[dict]:
        """Yield the agent's events as they happen (wake, step, gate,
        channel_reply, end, approval_requested…). Stop iterating to disconnect."""
        req = urllib.request.Request(self.url + "/stream")
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode().rstrip("\n")
                if line.startswith("data: "):
                    yield json.loads(line[6:])
