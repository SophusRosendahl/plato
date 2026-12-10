"""Events, the inbox, channel history, and the agent's delivery path."""

import re
import threading
import time

import pytest

from plato import Agent, Event, History, Inbox, ScriptedModel


def chat_event(text, actor="user"):
    return Event(surface="chat", artifact_id="thread:agent", artifact_type="thread",
                 actor_type="human", actor_id=actor, text=text)


# ── events ───────────────────────────────────────────────────────────────
def test_malformed_events_are_rejected():
    with pytest.raises(ValueError, match="actor_type"):
        Event(surface="chat", artifact_id="a", artifact_type="t", actor_type="robot", actor_id="x")
    with pytest.raises(ValueError, match="surface"):
        Event(surface="", artifact_id="a", artifact_type="t", actor_type="human", actor_id="x")


# ── the inbox ────────────────────────────────────────────────────────────
def test_take_only_removes_what_was_shown(tmp_path):
    inbox = Inbox(tmp_path / "inbox.jsonl")
    shown = chat_event("1")
    inbox.add(shown)
    inbox.add(chat_event("2"))
    taken = inbox.take({shown.event_id})
    assert [e.text for e in taken] == ["1"]
    assert [e.text for e in inbox.pending()] == ["2"]


def test_put_back_returns_items_to_the_front(tmp_path):
    inbox = Inbox(tmp_path / "inbox.jsonl")
    first = chat_event("first")
    inbox.add(first)
    taken = inbox.take({first.event_id})
    inbox.add(chat_event("later"))
    inbox.put_back(taken)
    assert [e.text for e in inbox.pending()] == ["first", "later"]


def test_inbox_survives_a_restart(tmp_path):
    Inbox(tmp_path / "inbox.jsonl").add(chat_event("persisted"))
    assert [e.text for e in Inbox(tmp_path / "inbox.jsonl").pending()] == ["persisted"]


def test_wait_wakes_on_add(tmp_path):
    inbox = Inbox(tmp_path / "inbox.jsonl")
    seen = inbox.version
    threading.Timer(0.1, lambda: inbox.add(chat_event("x"))).start()
    t0 = time.time()
    assert inbox.wait(seen, timeout=5)
    assert time.time() - t0 < 2


# ── channel history ──────────────────────────────────────────────────────
def test_history_orders_and_bounds(tmp_path):
    h = History(tmp_path / "h.jsonl")
    evs = [h.append(chat_event(str(i))) for i in range(5)]
    assert [e.seq for e in evs] == [1, 2, 3, 4, 5]
    assert [e.text for e in h.recent("thread:agent", limit=2)] == ["3", "4"]
    assert [e.text for e in h.recent("thread:agent", limit=2, exclude={evs[4].event_id})] == ["2", "3"]
    assert h.count("thread:agent") == 5 and h.get(evs[1].event_id).text == "1"
    assert [e.text for e in h.after(3)] == ["3", "4"]
    assert [e.text for e in History(tmp_path / "h.jsonl").all()] == ["0", "1", "2", "3", "4"]  # reloads


# ── the agent ────────────────────────────────────────────────────────────
def test_agent_replies_are_kept_and_recalled_next_wake(tmp_path):
    model = ScriptedModel(['reply("Nice to meet you, Ada."); stop("greeted")',
                           'reply("You said your name is Ada."); stop("answered")'])
    agent = Agent(tmp_path / "ws", model)
    agent.send("hi, I'm Ada")
    agent.wake()
    agent.send("what's my name?")
    agent.wake()
    ctx = re.sub(r" \(e[0-9a-f]+\)", "", model.calls[1][1]["content"])   # lines carry message ids
    assert "--- recent conversation ---\nUser: hi, I'm Ada\nYou: Nice to meet you, Ada." in ctx
    recall = ctx.split("--- recent conversation ---")[1].split("--- inbox ---")[0]
    assert "what's my name?" not in recall                             # trigger not duplicated
    assert agent.chat.history.all()[-1].text == "You said your name is Ada."


def test_events_without_a_rule_are_observed_but_do_not_wake(tmp_path):
    seen = []
    agent = Agent(tmp_path / "ws", ScriptedModel([]), on_event=lambda k, d: seen.append(d) if k == "gate" else None)
    decision = agent.deliver(Event(surface="edit", artifact_id="file:plan.md", artifact_type="file",
                                   actor_type="human", actor_id="user"))
    assert not decision and decision.reason == "no-rule"
    assert agent.wake() is None and agent.inbox.pending() == []
    assert seen[0]["reason"] == "no-rule"


def test_trace_explains_gate_decisions(tmp_path):
    agent = Agent(tmp_path / "ws", ScriptedModel(['reply("ok"); stop("x")']))
    agent.deliver(Event(surface="edit", artifact_id="file:d.md", artifact_type="file",
                        actor_type="human", actor_id="user"))
    agent.send("hello")
    r = agent.wake()
    gates = [ln for ln in r.trace_path.read_text().splitlines() if '"kind": "gate"' in ln]
    assert any('"reason": "no-rule"' in g and '"surface": "edit"' in g for g in gates)
    assert any('"reason": "chat-message"' in g for g in gates)
