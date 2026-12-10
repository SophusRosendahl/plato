"""Approval: held tool calls, asked through a channel, decided by a person."""

import pytest

from plato import Agent, Channel, Chat, Rule, ScriptedModel, tool
from plato.approval import NotPending

SENT = []


@tool(approval="ask")
def send_email(to: str, subject: str, body: str = "") -> str:
    """Send an email."""
    SENT.append((to, subject, body))
    return f"sent to {to}"


@pytest.fixture(autouse=True)
def clear_sent():
    SENT.clear()


def outputs_of(agent):
    out = []
    agent.on_event = lambda kind, data: out.append(data.get("output")) if kind == "step" else None
    return out


def held_agent(tmp_path, steps, **kw):
    heard = []
    agent = Agent(tmp_path / "ws", ScriptedModel(steps), tools=[send_email],
                  chat=Chat(on_message=heard.append), **kw)
    return agent, heard


def test_call_is_held_and_the_person_is_asked(tmp_path):
    agent, heard = held_agent(tmp_path, [
        'print(send_email("ada@example.com", "Agenda", body="See attached"))\n'
        'reply("I have asked for your OK to send it."); stop("x")'])
    out = outputs_of(agent)
    agent.send("email Ada the agenda")
    agent.wake()
    assert SENT == []                                                    # not run
    (a,) = agent.approvals.pending()
    assert a.tool == "send_email" and a.args == ["ada@example.com", "Agenda"] and a.kwargs == {"body": "See attached"}
    assert a.channel == "chat"
    assert heard[0] == f"Approval needed ({a.id}): send_email('ada@example.com', 'Agenda', body='See attached'). Approve or reject?"
    assert f"[held for approval {a.id}]" in out[0] and "has not run" in out[0]
    assert "send_email(to: str, subject: str, body: str = '') -> str  Send an email.  [needs approval]" \
        in agent.tool_schema["function"]["description"]


def test_approve_runs_the_call_and_the_agent_hears_the_result(tmp_path):
    agent, heard = held_agent(tmp_path, [
        'send_email("ada@example.com", "Agenda"); stop("x")',
        'reply("Sent."); stop("x")'])
    agent.send("email Ada")
    agent.wake()
    (a,) = agent.approvals.pending()
    agent.chat.approve(a.id)
    assert SENT == [("ada@example.com", "Agenda", "")]
    (item,) = agent.pending_inbox()
    assert item.label == f"Approval {a.id} approved by user" and item.channel == "chat"
    assert item.text == "send_email('ada@example.com', 'Agenda') was approved: 'sent to ada@example.com'"
    assert agent.wake().replies == ["Sent."]
    assert agent.approvals.get(a.id).status == "approved" and agent.approvals.pending() == []


def test_reject_does_not_run_and_passes_the_note(tmp_path):
    agent, _ = held_agent(tmp_path, ['send_email("bob@example.com", "Hi"); stop("x")'])
    agent.send("email Bob")
    agent.wake()
    (a,) = agent.approvals.pending()
    agent.chat.reject(a.id, "Bob left; send it to Carol")
    assert SENT == []
    (item,) = agent.pending_inbox()
    assert item.text.endswith("was rejected. Their note: Bob left; send it to Carol")
    with pytest.raises(NotPending, match="already rejected"):
        agent.decide(a.id, True)


def test_decided_after_a_restart(tmp_path):
    first, _ = held_agent(tmp_path, ['send_email("ada@example.com", "Later"); stop("x")'])
    first.send("email Ada")
    first.wake()
    (a,) = first.approvals.pending()
    second, _ = held_agent(tmp_path, ['reply("Done."); stop("x")'])   # a new process
    second.decide(a.id, True, by="ops")
    assert SENT == [("ada@example.com", "Later", "")]
    assert second.wake().replies == ["Done."]


def test_pending_approvals_are_shown_on_every_wake(tmp_path):
    agent, _ = held_agent(tmp_path, ['send_email("a@x.io", "S"); stop("x")', 'reply("ok"); stop("x")'])
    agent.send("go")
    agent.wake()
    agent.send("anything else?")
    agent.wake()
    (a,) = agent.approvals.pending()
    assert f"--- waiting for approval ---\n{a.id}  send_email('a@x.io', 'S')  (asked in chat" \
        in agent.model.calls[1][1]["content"]


def test_wrong_arguments_fail_at_call_time_and_are_not_held(tmp_path):
    agent, _ = held_agent(tmp_path, ['send_email("only-one-arg")', 'send_email("a", "b", body=object())',
                                     'reply("x"); stop("x")'])
    out = outputs_of(agent)
    agent.send("go")
    agent.wake()
    assert "TypeError" in out[0] and "missing a required argument" in out[0]
    assert "must be plain data" in out[1]
    assert agent.approvals.all() == []


def test_agent_approval_setting_overrides_and_denies(tmp_path):
    def post(text: str) -> str:
        """Post publicly."""
        return "posted"

    def wipe() -> str:
        """Delete everything."""
        return "wiped"

    agent = Agent(tmp_path / "ws", ScriptedModel(['print(post("hi"))\nwipe()', 'reply("x"); stop("x")']),
                  tools=[post, wipe, send_email], approval={"post": "ask", "wipe": "deny", "send_email": "allow"})
    out = outputs_of(agent)
    agent.send("go")
    agent.wake()
    assert "[held for approval" in out[0] and "NameError" in out[0] and "wipe" not in agent.registry.names()
    assert "[needs approval]" not in agent.registry.describe().split("send_email")[1].splitlines()[0]
    with pytest.raises(KeyError, match="no tool called 'nope'"):
        Agent(tmp_path / "ws2", ScriptedModel([]), approval={"nope": "ask"})
    with pytest.raises(ValueError, match="approval must be one of"):
        tool(approval="maybe")


def test_a_failing_tool_reports_the_error_to_the_agent(tmp_path):
    @tool(approval="ask")
    def flaky() -> str:
        """Fails."""
        raise ConnectionError("smtp down")

    agent = Agent(tmp_path / "ws", ScriptedModel(['flaky(); stop("x")']), tools=[flaky])
    agent.send("go")
    agent.wake()
    (a,) = agent.approvals.pending()
    assert agent.decide(a.id, True).result == "[error] ConnectionError: smtp down"
    assert "was approved: [error] ConnectionError: smtp down" in agent.pending_inbox()[0].text


class Tickets(Channel):
    """A channel that asks on the ticket itself."""
    name = "tickets"
    artifact_types = ("ticket",)
    gate_rules = (Rule("status", True, op="assigned", reason="assigned"),)
    asked: list = []

    def request_approval(self, approval) -> bool:
        self.asked.append(approval.id)
        return True


def test_asked_in_the_channel_the_work_came_from(tmp_path):
    tickets = Tickets()
    agent = Agent(tmp_path / "ws", ScriptedModel(['send_email("a@x.io", "S"); stop("x")']),
                  tools=[send_email], channels=[tickets])
    tickets.receive("ticket:T-1", "ticket", "status", "Email the client", op="assigned")
    agent.wake()
    (a,) = agent.approvals.pending()
    assert a.channel == "tickets" and tickets.asked == [a.id]
    assert [h.text for h in agent.chat.history.all()] == []          # chat wasn't used


def test_no_channel_can_ask(tmp_path):
    agent = Agent(tmp_path / "ws", ScriptedModel(['print(send_email("a@x.io", "S")); stop("x")']),
                  tools=[send_email], chat=False, channels=[Tickets()])
    agent.channels["tickets"].request_approval = lambda a: False
    out = outputs_of(agent)
    agent.channels["tickets"].receive("ticket:T-2", "ticket", "status", "go", op="assigned")
    agent.wake()
    assert "no channel could ask anyone" in out[0]
    assert agent.approvals.pending()[0].channel is None
