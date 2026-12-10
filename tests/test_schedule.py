"""Schedules: parsing times, firing once or on repeat, surviving restarts,
and arriving in the inbox like any other event."""

import threading
import time
from datetime import datetime, timedelta

import pytest

from plato import Agent, Chat, ScriptedModel
from plato.schedule import Schedules, parse_span, parse_when

NOW = datetime(2026, 12, 10, 14, 30).astimezone()


def test_parse_when_forms():
    assert parse_when("in 2h", NOW) == NOW + timedelta(hours=2)
    assert parse_when("in 1h30m", NOW) == NOW + timedelta(minutes=90)
    assert parse_when("16:00", NOW) == NOW.replace(hour=16, minute=0)
    assert parse_when("09:00", NOW) == (NOW + timedelta(days=1)).replace(hour=9, minute=0)  # passed today
    assert parse_when("tomorrow 08:15", NOW) == (NOW + timedelta(days=1)).replace(hour=8, minute=15)
    assert parse_when("2026-12-24 18:00", NOW).strftime("%Y-%m-%d %H:%M") == "2026-12-24 18:00"
    assert parse_when(datetime(2027, 1, 1, 9, 0), NOW).tzinfo is not None


@pytest.mark.parametrize("bad", ["soon", "in a bit", "25:00", "next week"])
def test_parse_when_explains_what_it_accepts(bad):
    with pytest.raises(ValueError, match="use e.g."):
        parse_when(bad, NOW)


def test_parse_span():
    assert parse_span("30m") == 1800 and parse_span("1d") == 86400 and parse_span(90) == 90
    with pytest.raises(ValueError):
        parse_span("hourly")


def test_too_frequent_and_empty_are_refused(tmp_path):
    s = Schedules(tmp_path / "s.json")
    with pytest.raises(ValueError, match="shortest repeat"):
        s.add("in 1m", "x", every="10s")
    with pytest.raises(ValueError, match="needs a note"):
        s.add("in 1m", "  ")


def test_one_off_fires_once_and_is_gone(tmp_path):
    s = Schedules(tmp_path / "s.json")
    s.add("in 10m", "stretch", now=NOW)
    assert s.pop_due(NOW + timedelta(minutes=5)) == []
    fired = s.pop_due(NOW + timedelta(minutes=11))
    assert [x.note for x, _ in fired] == ["stretch"]
    assert s.all() == [] and s.pop_due(NOW + timedelta(days=1)) == []


def test_repeat_missed_many_times_fires_once_then_moves_on(tmp_path):
    s = Schedules(tmp_path / "s.json")
    s.add("15:00", "check the build", every="1h", now=NOW)
    later = NOW + timedelta(hours=5, minutes=10)          # down for five hours
    assert len(s.pop_due(later)) == 1                     # one catch-up, not five
    (nxt,) = s.all()
    assert nxt.due_at > later and nxt.due_at.minute == 0  # stays on the hour
    assert s.pop_due(later) == []


def test_schedules_survive_a_restart(tmp_path):
    Schedules(tmp_path / "s.json").add("in 1h", "water the plants", now=NOW)
    (s,) = Schedules(tmp_path / "s.json").all()
    assert s.note == "water the plants" and s.due_at == NOW + timedelta(hours=1)


def test_agent_schedules_with_its_tool_and_the_note_comes_back_in_chat(tmp_path):
    heard = []
    model = ScriptedModel([
        'print(schedule("in 2h", "Remind the user to call the dentist."))\n'
        'reply("I will remind you in two hours."); stop("Scheduled a reminder.")',
        'reply("Reminder: call the dentist."); stop("Reminded.")',
    ])
    agent = Agent(tmp_path / "ws", model, chat=Chat(on_message=heard.append))
    agent.send("remind me to call the dentist in 2 hours")
    agent.wake()
    (sched,) = agent.schedules.all()
    assert sched.by == "agent" and "dentist" in sched.note
    assert agent.wake() is None                            # not due yet

    agent.fire_due(datetime.now().astimezone() + timedelta(hours=2, seconds=1))
    (item,) = agent.pending_inbox()
    assert item.channel == "chat" and item.label == f"Schedule {sched.id} is due"
    result = agent.wake()
    assert result.replies == ["Reminder: call the dentist."]
    context = model.calls[1][1]["content"]
    assert f"Schedule {sched.id} is due: Remind the user to call the dentist." in context
    assert "→ Reply in: reply(message)" in context
    assert agent.schedules.all() == []


def test_upcoming_schedules_are_shown_on_every_wake(tmp_path):
    model = ScriptedModel([], default='reply("ok"); stop("x")')
    agent = Agent(tmp_path / "ws", model)
    agent.schedule("in 3h", "Send the weekly digest.", every="1w")
    agent.send("hi")
    agent.wake()
    context = model.calls[0][1]["content"]
    assert "--- schedules (upcoming) ---" in context and "every 1w  Send the weekly digest." in context


def test_missed_schedule_fires_on_restart_and_says_so(tmp_path):
    first = Agent(tmp_path / "ws", ScriptedModel([]))
    first.schedules.add("in 1h", "Post the standup summary.", by="code",
                        now=datetime.now().astimezone() - timedelta(hours=3))
    model = ScriptedModel(['reply("Posting it now."); stop("x")'])
    second = Agent(tmp_path / "ws", model)                  # a new process, hours later
    assert second.wake().replies == ["Posting it now."]
    assert "missed while dormant" in model.calls[0][1]["content"]


def test_cancel_and_list_tools(tmp_path):
    model = ScriptedModel([
        's = schedule("in 1d", "a"); t = schedule("in 2d", "b")\n'
        'print(cancel_schedule(s.split()[1])); print(cancel_schedule("s-nope")); print(list_schedules())\n'
        'reply("done"); stop("x")'])
    agent = Agent(tmp_path / "ws", model)
    agent.send("go")
    out = []
    agent.on_event = lambda kind, data: out.append(data.get("output", "")) if kind == "step" else None
    agent.wake()
    assert "cancelled s-" in out[0] and "[no schedule 's-nope']" in out[0]
    assert [s.note for s in agent.schedules.all()] == ["b"]


def test_code_schedule_checks_the_answer_channel(tmp_path):
    agent = Agent(tmp_path / "ws", ScriptedModel([]))
    with pytest.raises(ValueError, match="no such channel"):
        agent.schedule("in 1h", "x", answer="email")


def test_schedule_fired_by_the_gate_log_and_observers(tmp_path):
    seen = []
    agent = Agent(tmp_path / "ws", ScriptedModel([]), on_event=lambda k, d: seen.append((k, d)))
    agent.schedules.add("in 1m", "ping", by="code", now=datetime.now().astimezone() - timedelta(minutes=2))
    agent.fire_due()
    assert [d["reason"] for k, d in seen if k == "gate"] == ["scheduled"]


def test_serve_wakes_on_a_schedule_with_no_message(tmp_path):
    heard = []
    agent = Agent(tmp_path / "ws", ScriptedModel([], default='reply("Time to stretch."); stop("x")'),
                  chat=Chat(on_message=heard.append))
    agent.schedule(datetime.now() + timedelta(seconds=0.5), "Tell the user to stretch.")
    stop = threading.Event()
    t = threading.Thread(target=agent.serve, kwargs={"stop": stop, "poll": 5.0}, daemon=True)
    t.start()
    end = time.time() + 4
    while time.time() < end and not heard:
        time.sleep(0.05)
    stop.set()
    t.join(timeout=3)
    assert heard == ["Time to stretch."]
