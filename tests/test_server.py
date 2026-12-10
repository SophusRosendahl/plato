"""The HTTP API and its Python client, over real HTTP on a free port."""

import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from plato import Agent, Channel, Rule, ScriptedModel, tool
from plato.client import PlatoClient, PlatoError
from plato.server import serve_http

TOKEN = "s3cret"


class Tickets(Channel):
    name = "tickets"
    artifact_types = ("ticket",)
    gate_rules = (Rule("status", True, op="assigned", answer="chat", reason="assigned"),)


@tool(approval="ask")
def deploy(env: str) -> str:
    """Deploy."""
    return f"deployed to {env}"


@pytest.fixture
def served(tmp_path):
    servers = []

    def start(steps, **kw):
        agent = Agent(tmp_path / f"ws{len(servers)}", ScriptedModel(steps, default='reply("ok"); stop("x")'),
                      channels=[Tickets()], tools=[deploy], **kw)
        server = serve_http(agent, port=0, token=TOKEN)
        servers.append(server)
        return agent, PlatoClient(server.url, token=TOKEN, timeout=10)
    yield start
    for s in servers:
        s.stop()


def wait_for(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def test_chat_round_trip_and_history(served):
    agent, c = served(['reply("Hello over HTTP."); stop("x")'])
    assert c.health()["channels"] == ["chat", "tickets"]
    sent = c.chat("hi", author="ada")
    assert sent["woke"] is True and sent["reason"] == "chat-message" and sent["event"]["actor_id"] == "ada"
    assert wait_for(lambda: any(e["text"] == "Hello over HTTP." for e in c.history("chat")))
    seq = c.history("chat")[0]["seq"]
    assert [e["text"] for e in c.history("chat", after=seq)] == ["Hello over HTTP."]


def test_stream_shows_the_wake_live(served):
    agent, c = served(['reply("streamed"); stop("x")'])
    kinds, replies = [], []

    def listen():
        for ev in c.stream(timeout=10):
            kinds.append(ev["kind"])
            if ev["kind"] == "channel_reply":
                replies.append(ev["text"])
            if ev["kind"] == "end":
                return
    t = threading.Thread(target=listen, daemon=True)
    t.start()
    time.sleep(0.3)  # let the stream connect
    c.chat("go")
    t.join(timeout=10)
    assert replies == ["streamed"] and kinds[0] == "gate" and "wake" in kinds and kinds[-1] == "end"


def test_channel_events_report_the_gate_decision(served):
    agent, c = served([])
    woke = c.event("tickets", "ticket:T-1", "ticket", "status", "Fix login", op="assigned")
    quiet = c.event("tickets", "ticket:T-1", "ticket", "comment", "fyi")
    assert woke["woke"] is True and woke["reason"] == "assigned"
    assert quiet["woke"] is False and quiet["reason"]
    assert [e["text"] for e in c.history("tickets")] == ["Fix login", "fyi"]


def test_schedules_todos_inbox_and_usage(served):
    agent, c = served([])
    s = c.schedule("in 2h", "Check the deploy.", every="1d")
    assert [x["id"] for x in c.schedules()] == [s["id"]] and s["every"] == 86400
    assert c.cancel_schedule(s["id"]) == {"cancelled": s["id"]} and c.schedules() == []
    agent.ws.add_todo("Write the report")
    assert c.todos()[0]["title"] == "Write the report"
    assert isinstance(c.inbox(), list)
    assert set(c.usage()) == {"today", "month", "over_limit"}


def test_approvals_over_http(served):
    agent, c = served(['deploy("prod"); stop("x")', 'reply("Deployed."); stop("x")'])
    c.chat("ship it")
    assert wait_for(lambda: c.approvals())
    (a,) = c.approvals()
    assert a["call"] == "deploy('prod')"
    decided = c.decide(a["id"], True, by="ops")
    assert decided["status"] == "approved" and decided["result"] == "'deployed to prod'"
    assert wait_for(lambda: any(e["text"] == "Deployed." for e in c.history("chat")))
    with pytest.raises(PlatoError, match="already approved"):
        c.decide(a["id"], False)


def test_errors_are_json_with_a_reason(served):
    agent, c = served([])
    with pytest.raises(PlatoError) as e:
        PlatoClient(c.url, token="wrong").health()
    assert e.value.status == 401
    for call, status, text in [
        (lambda: c.chat("  "), 400, "'text' is required"),
        (lambda: c.history("nope"), 404, "no channel 'nope' (channels: chat, tickets)"),
        (lambda: c.event("tickets", "t", "ticket", ""), 400, "missing: surface"),
        (lambda: c.schedule("whenever", "x"), 400, "can't read 'whenever' as a time"),
        (lambda: c.cancel_schedule("s-none"), 404, "no schedule 's-none'"),
        (lambda: c._request("GET", "/nope"), 404, "no route GET /nope"),
        (lambda: c._request("POST", "/approvals/a-1", {"approve": "yes"}), 400, "must be true or false"),
    ]:
        with pytest.raises(PlatoError) as e:
            call()
        assert e.value.status == status and text in e.value.message, e.value
    raw = urllib.request.Request(c.url + "/chat", data=b"not json", method="POST",
                                 headers={"Authorization": f"Bearer {TOKEN}"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(raw)
    assert e.value.code == 400 and "not JSON" in json.loads(e.value.read())["error"]


def test_no_token_means_localhost_only(tmp_path):
    agent = Agent(tmp_path / "ws", ScriptedModel([]))
    with pytest.raises(ValueError, match="without a token"):
        serve_http(agent, host="0.0.0.0", port=0)
    server = serve_http(agent, port=0)
    try:
        assert PlatoClient(server.url).health()["ok"] is True
    finally:
        server.stop()


def test_plato_serve_cli_loads_an_app(tmp_path):
    (tmp_path / "myapp.py").write_text(
        "from plato import Agent, ScriptedModel\n"
        "agent = Agent('ws', ScriptedModel([], default='reply(\"hi from the CLI\"); stop(\"x\")'))\n")
    with socket.socket() as sock:  # a free port
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {"PATH": "", "PYTHONPATH": str(Path(__file__).resolve().parent.parent), "PLATO_TOKEN": TOKEN}
    proc = subprocess.Popen([sys.executable, "-m", "plato", "serve", "myapp:agent", "--port", str(port)],
                            cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    c = PlatoClient(f"http://127.0.0.1:{port}", token=TOKEN, timeout=5)

    def up():
        try:
            return c.health()["ok"]
        except OSError:
            return False
    try:
        assert wait_for(up, timeout=15), proc.stderr.read() if proc.poll() is not None else "not up"
        c.chat("hello")
        assert wait_for(lambda: any(e["text"] == "hi from the CLI" for e in c.history()))
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=5)
    assert f"serving agent 'agent' at http://127.0.0.1:{port}  (token required" in out
