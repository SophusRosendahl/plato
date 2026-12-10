"""The should_respond gate: universal checks, then your rules."""

import pytest

from plato import Chat
from plato.should_respond import ArtifactView, Participant, Policy, Rule, should_respond


# ── the gate (pure) ──────────────────────────────────────────────────────
CHAT = Policy(rules=Chat().gate_rules)  # what the built-in chat channel contributes


def gate(surface, actor=("human", "u"), artifact="thread", op=None, payload=None, vis="all",
         me="agent", policy=CHAT):
    ev = {"surface": surface, "actor_type": actor[0], "actor_id": actor[1], "op": op,
          "payload": payload or {}, "visibility": vis}
    return should_respond(Participant(me), ev, ArtifactView(artifact), policy)


TICKETS = Policy().with_rules(
    Rule("status", False, op="rename", reason="bookkeeping"),
    Rule("status", True, actor_type="human", reason="status-change"),
    Rule("note", True),
)


@pytest.mark.parametrize("kwargs,respond,surface,reason", [
    # universal checks
    (dict(surface="chat", actor=("agent", "agent")), False, None, "self-trigger"),
    (dict(surface="chat", vis="someone-else"), False, None, "not-visible"),
    (dict(surface="chat", vis="x, agent"), True, "chat", "chat-message"),
    (dict(surface="chat", payload={"to": ["bob"]}), False, None, "addressed-to-others"),
    (dict(surface="chat", payload={"to": ["agent"]}), True, "chat", "chat-message"),
    # the gate has no built-in rules; chat's own rule routes chat to the chat channel
    (dict(surface="chat", policy=Policy()), False, None, "no-rule"),
    (dict(surface="chat"), True, "chat", "chat-message"),
    (dict(surface="chat", artifact="file"), True, "chat", "chat-message"),     # chat anywhere → chat
    (dict(surface="chat", actor=("agent", "other-agent")), True, "chat", "chat-message"),
    # everything else needs a rule
    (dict(surface="note", artifact="ticket"), False, None, "no-rule"),
    (dict(surface="edit", artifact="file"), False, None, "no-rule"),
    # with rules: first match wins, answers on the artifact
    (dict(surface="note", artifact="ticket", policy=TICKETS), True, "ticket", "note"),
    (dict(surface="status", artifact="ticket", op="rename", policy=TICKETS), False, None, "bookkeeping"),
    (dict(surface="status", artifact="ticket", op="moved", policy=TICKETS), True, "ticket", "status-change"),
    (dict(surface="status", artifact="ticket", actor=("system", "cron"), policy=TICKETS),
     False, None, "no-rule"),
    (dict(surface="note", artifact="thread", policy=TICKETS), True, "thread", "note"),  # no special artifacts
])
def test_gate_branches(kwargs, respond, surface, reason):
    d = gate(**kwargs)
    assert (d.respond, d.surface, d.reason) == (respond, surface, reason)
    assert bool(d) is respond


def test_rule_can_send_answers_to_chat():
    policy = Policy().with_rules(Rule("upload", True, answer="chat"))
    assert gate("upload", artifact="file", policy=policy).surface == "chat"


# ── the log ──────────────────────────────────────────────────────────────
