"""Add a channel: a new way for work to reach the agent, and for it to answer.

    python examples/add_a_channel.py

A channel is one small class. This one is an email inbox:

    artifact_types  each correspondent is an artifact, `email:<address>`
    gate_rules      a person's email wakes the agent
    tail_parts      the subject plus your recent emails with that person
    tools()         send_email(...), how the agent answers here
    reply_hint()    the `→ Reply in:` line telling the agent where to answer

Plug in your real mail: call `inbox.deliver(...)` from your mail webhook, and
send for real inside `send_email` (here, sent mail is just collected in `sent`).
"""

import os
from pathlib import Path

from plato import Agent, Channel, PayloadField, RecentEvents, Rule, ScriptedModel, ToolRegistry, connect

WORKSPACE = Path(__file__).parent / "workspace" / "add_a_channel"


class EmailInbox(Channel):
    name = "email"
    artifact_types = ("email",)
    gate_rules = (Rule("message", True, actor_type="human", reason="inbound-email"),)
    tail_parts = (PayloadField("subject", "Subject: {value}"),
                  RecentEvents(surfaces=("message",), limit=4, max_chars=400))
    guidance = "--- email ---\nReply with send_email(). Write it like an email: complete and polite."

    def __init__(self) -> None:
        self.sent: list[tuple[str, str, str]] = []  # a real channel would hand these to SMTP / an API

    def deliver(self, sender: str, subject: str, body: str):
        """An email arrived (call this from your mail webhook)."""
        return self.receive(f"email:{sender}", "email", "message", body, actor_id=sender,
                            sender=sender, subject=subject)

    def tools(self) -> ToolRegistry:
        reg = ToolRegistry()

        @reg.tool(group="Email")
        def send_email(to: str, subject: str, body: str) -> str:
            """Send an email."""
            self.sent.append((to, subject, body))
            self.act(f"email:{to}", "email", "message", body, subject=subject)  # recorded in the history
            return f"sent to {to}"

        return reg

    def label(self, event) -> str:
        return f"Email from {event.payload.get('sender')}"

    def reply_hint(self, item) -> str:
        m = item.meta
        return f"send_email(to={m['sender']!r}, subject={'Re: ' + m['subject']!r}, body='...')"


def model():
    if os.environ.get("PLATO_MODEL"):
        return connect(os.environ["PLATO_MODEL"])
    print("(no PLATO_MODEL: a scripted stand-in plays the model)")
    return ScriptedModel(['send_email("ada@example.com", "Re: Tuesday?", "Hi Ada,\\n\\nTuesday at 10 works. '
                          'See you then.\\n\\nBest")\nstop("Answered Ada.")'])


def main() -> None:
    inbox = EmailInbox()
    agent = Agent(WORKSPACE, model(), channels=[inbox], chat=False)  # email only, no chat
    inbox.deliver("ada@example.com", "Tuesday?", "Hi! Could we meet on Tuesday morning?")
    print("email from ada@example.com › Hi! Could we meet on Tuesday morning?")
    agent.wake()
    for to, subject, body in inbox.sent:
        print(f"\nagent sent to {to}: {subject}\n{body}")


if __name__ == "__main__":
    main()
