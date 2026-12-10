"""HTTP API: run an agent as a service other programs talk to.

    plato serve myapp:agent --port 8765          # myapp.py builds the agent
    PLATO_TOKEN=… plato serve myapp:agent --host 0.0.0.0

or from Python: `serve_http(agent, port=8765, token=...)`. Standard library
only. The agent runs always-on in the same process (`agent.serve()`), so
anything posted here wakes it as a chat message would.

Every request needs `Authorization: Bearer <token>` when a token is set. A
server without a token only listens on localhost.

    GET    /health                         ok, agent id, busy
    POST   /chat                           {"text", "author"?, "reply_to"?}  a chat message
    POST   /channels/<name>/events         {"artifact_id", "artifact_type", "surface", "text",
                                            "op"?, "actor_id"?, "actor_type"?, "parent_id"?, "payload"?}
    GET    /channels/<name>/history?after=N   events after seq N (both sides)
    GET    /inbox                          what the agent hasn't handled yet
    GET    /todos                          the todo list
    GET    /schedules  POST /schedules  DELETE /schedules/<id>
    GET    /approvals                      held tool calls waiting for a decision
    POST   /approvals/<id>                 {"approve": true|false, "note"?, "by"?}
    GET    /usage                          tokens (and cost, if priced) today and this month
    GET    /stream                         server-sent events: everything the agent does, live

Posting to a channel returns the event and the gate's decision on it.
"""

from __future__ import annotations

import hmac
import json
import queue
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from plato.agent import Agent
from plato.approval import NotPending

LOOPBACK = ("127.0.0.1", "localhost", "::1")


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status, self.message = status, message


class AgentServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, agent: Agent, host: str, port: int, token: str | None) -> None:
        if not token and host not in LOOPBACK:
            raise ValueError(f"refusing to serve on {host!r} without a token; set one, or use host='127.0.0.1'")
        super().__init__((host, port), Handler)
        self.agent, self.token = agent, token
        self.stop_agent = threading.Event()
        self._listeners: list[queue.Queue] = []
        self._lock = threading.Lock()
        self._gate: dict[str, dict] = {}  # event id -> gate decision, for POST replies
        previous = agent.on_event

        def fan_out(kind: str, data: dict) -> None:
            if previous:
                previous(kind, data)
            if kind == "gate":
                if len(self._gate) > 1000:  # only POST replies read these; don't grow forever
                    self._gate.clear()
                self._gate[data["event"]] = data
            line = json.dumps({"kind": kind, **data}, default=str)
            with self._lock:
                for q in self._listeners:
                    q.put(line)
        agent.on_event = fan_out

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{port}"

    def listen(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self._lock:
            self._listeners.append(q)
        return q

    def unlisten(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._listeners:
                self._listeners.remove(q)

    def start(self) -> AgentServer:
        """Run the HTTP server and the agent in background threads."""
        threading.Thread(target=self.agent.serve, kwargs={"stop": self.stop_agent}, daemon=True).start()
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        self.stop_agent.set()
        with self._lock:
            for q in self._listeners:
                q.put(None)
        self.shutdown()
        self.server_close()


def serve_http(agent: Agent, host: str = "127.0.0.1", port: int = 8765, token: str | None = None) -> AgentServer:
    """Start serving `agent` over HTTP in the background; returns the server (`.url`, `.stop()`)."""
    return AgentServer(agent, host, port, token).start()


class Handler(BaseHTTPRequestHandler):
    server: AgentServer
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:  # quiet by default
        pass

    # ── plumbing ─────────────────────────────────────────────────────────
    def _send(self, status: int, body) -> None:
        data = json.dumps(body, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            body = json.loads(self.rfile.read(length))
        except json.JSONDecodeError as e:
            raise ApiError(400, f"body is not JSON: {e}") from None
        if not isinstance(body, dict):
            raise ApiError(400, "body must be a JSON object")
        return body

    def _authorized(self) -> bool:
        if not self.server.token:
            return True
        given = self.headers.get("Authorization", "")
        return hmac.compare_digest(given.encode(), f"Bearer {self.server.token}".encode())

    def _handle(self, method: str) -> None:
        if not self._authorized():
            return self._send(401, {"error": "missing or wrong token (Authorization: Bearer <token>)"})
        url = urlparse(self.path)
        parts = [p for p in url.path.split("/") if p]
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            if parts == ["stream"] and method == "GET":
                return self._stream()
            status, body = self._route(method, parts, query)
        except ApiError as e:
            status, body = e.status, {"error": e.message}
        except (KeyError, NotPending, ValueError, TypeError) as e:
            status, body = 400, {"error": str(e).strip("'\"")}
        self._send(status, body)

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle("DELETE")

    # ── routes ───────────────────────────────────────────────────────────
    def _route(self, method: str, parts: list[str], query: dict) -> tuple[int, object]:
        agent = self.server.agent
        match method, parts:
            case "GET", ["health"]:
                return 200, {"ok": True, "agent": agent.agent_id, "busy": agent.busy,
                             "channels": list(agent.channels)}
            case "POST", ["chat"]:
                body = self._body()
                if not str(body.get("text", "")).strip():
                    raise ApiError(400, "'text' is required")
                ev = agent.chat.send(str(body["text"]), author=body.get("author"), reply_to=body.get("reply_to"))
                return 201, self._delivered(ev)
            case "POST", ["channels", name, "events"]:
                ch = self._channel(name)
                body = self._body()
                missing = [k for k in ("artifact_id", "artifact_type", "surface") if not body.get(k)]
                if missing:
                    raise ApiError(400, f"missing: {', '.join(missing)}")
                ev = ch.receive(body["artifact_id"], body["artifact_type"], body["surface"], str(body.get("text", "")),
                                actor_id=body.get("actor_id"), actor_type=body.get("actor_type", "human"),
                                op=body.get("op"), parent_id=body.get("parent_id"), **(body.get("payload") or {}))
                return 201, self._delivered(ev)
            case "GET", ["channels", name, "history"]:
                after = int(query.get("after", 0))
                return 200, [e.to_dict() for e in self._channel(name).history.after(after)]
            case "GET", ["inbox"]:
                return 200, [asdict(i) for i in agent.pending_inbox()]
            case "GET", ["todos"]:
                return 200, [asdict(t) for t in agent.ws.todos()]
            case "GET", ["schedules"]:
                return 200, [asdict(s) for s in agent.schedules.all()]
            case "POST", ["schedules"]:
                body = self._body()
                if not body.get("when") or not body.get("note"):
                    raise ApiError(400, "'when' and 'note' are required")
                s = agent.schedule(body["when"], body["note"], body.get("every"), body.get("answer"))
                return 201, asdict(s)
            case "DELETE", ["schedules", schedule_id]:
                if not agent.schedules.cancel(schedule_id):
                    raise ApiError(404, f"no schedule {schedule_id!r}")
                return 200, {"cancelled": schedule_id}
            case "GET", ["approvals"]:
                return 200, [asdict(a) | {"call": a.call} for a in agent.approvals.pending()]
            case "POST", ["approvals", approval_id]:
                body = self._body()
                if not isinstance(body.get("approve"), bool):
                    raise ApiError(400, "'approve' must be true or false")
                a = agent.decide(approval_id, body["approve"], by=body.get("by"), note=body.get("note", ""))
                return 200, asdict(a) | {"call": a.call}
            case "GET", ["usage"]:
                today, month = agent.usage.today(), agent.usage.this_month()
                return 200, {"today": today | {"cost": agent.usage.cost(today)},
                             "month": month | {"cost": agent.usage.cost(month)},
                             "over_limit": agent.usage.exceeded()}
        raise ApiError(404, f"no route {method} /{'/'.join(parts)}")

    def _channel(self, name: str):
        ch = self.server.agent.channels.get(name)
        if ch is None:
            raise ApiError(404, f"no channel {name!r} (channels: {', '.join(self.server.agent.channels)})")
        return ch

    def _delivered(self, ev) -> dict:
        gate = self.server._gate.pop(ev.event_id, None)
        return {"event": ev.to_dict(), "woke": bool(gate and gate["respond"]),
                "reason": gate["reason"] if gate else None}

    def _stream(self) -> None:
        q = self.server.listen()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()
            while True:
                try:
                    line = q.get(timeout=15)
                except queue.Empty:
                    line = ""  # keep-alive comment
                if line is None:
                    return
                self.wfile.write((f"data: {line}\n\n" if line else ": ping\n\n").encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.server.unlisten(q)
            self.close_connection = True
