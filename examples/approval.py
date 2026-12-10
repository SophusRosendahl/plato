"""Approval: a tool that only runs once a person says yes.

    python examples/approval.py ask "Email Ada the agenda for Monday"
    python examples/approval.py pending
    python examples/approval.py approve a-1f2e3d          # or: reject a-1f2e3d "Not yet"
    python examples/approval.py reset

Each command is a separate process. `send_email` is marked
`@tool(approval="ask")`, so when the agent calls it, nothing is sent: the call
is held in `approvals.json` and the person is asked in chat. `approve` (later,
in another process) runs the held call, and the agent wakes to the result;
`reject` passes your note to the agent instead.
"""

import os
import re
import shutil
import sys
from pathlib import Path

from plato import Agent, Chat, ScriptedModel, connect, tool

WORKSPACE = Path(__file__).parent / "workspace" / "approval"
OUTBOX = WORKSPACE / "outbox.txt"  # where this example's "email" goes


@tool(approval="ask")
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email (asks the user first)."""
    with OUTBOX.open("a", encoding="utf-8") as f:
        f.write(f"To: {to}\nSubject: {subject}\n\n{body}\n---\n")
    return f"sent to {to}"


def decided_stand_in(messages):
    """Tell the person how it went, from the decision in the inbox."""
    context = messages[1]["content"]
    if "was approved" in context:
        return 'reply("Done: the agenda is sent to Ada.")\nstop("Sent the agenda after approval.")'
    note = re.search(r"Their note: (.*)", context)
    why = f' You said: "{note.group(1)}".' if note else ""
    return f'reply({("OK, I did not send it." + why + " Tell me what to change.")!r})\nstop("Email rejected.")'


STAND_IN = {  # what a scripted stand-in does for each command, without a real model
    "ask": ('print(send_email("ada@example.com", "Agenda for Monday",\n'
            '                 "Hi Ada,\\n\\n1. Roadmap\\n2. Hiring\\n3. AOB\\n"))\n'
            'stop("Asked to send the agenda; waiting for approval.")'),
    "approve": decided_stand_in,
    "reject": decided_stand_in,
}


def model(command: str):
    if os.environ.get("PLATO_MODEL"):
        return connect(os.environ["PLATO_MODEL"])
    print("(no PLATO_MODEL: a scripted stand-in plays the model)")
    return ScriptedModel([STAND_IN[command]])


def make_agent(model_) -> Agent:
    return Agent(WORKSPACE, model_, tools=[send_email],
                 chat=Chat(on_message=lambda text: print("agent ›", text)))


def main(argv: list[str]) -> None:
    command, rest = (argv[0] if argv else "pending"), argv[1:]
    if command == "reset":
        shutil.rmtree(WORKSPACE, ignore_errors=True)
        return print("workspace cleared")
    if command == "pending":
        return print(make_agent(ScriptedModel([])).approvals.render_pending() or "(nothing is waiting)")
    if command == "ask":
        agent = make_agent(model("ask"))
        print("you   ›", " ".join(rest) or "Email Ada the agenda")
        agent.send(" ".join(rest) or "Email Ada the agenda")
        agent.wake()
        sent = OUTBOX.read_text(encoding="utf-8").count("---") if OUTBOX.exists() else 0
        return print(f"(outbox: {sent} email(s) sent so far)")
    if command in ("approve", "reject") and rest:
        agent = make_agent(model(command))
        note = " ".join(rest[1:])
        print(f"you   › {command} {rest[0]}" + (f" ({note})" if note else ""))
        try:
            agent.decide(rest[0], command == "approve", note=note)  # runs the held call if approved
        except (KeyError, ValueError) as e:  # unknown id, or already decided
            sys.exit(str(e).strip("'\""))
        agent.wake()                                            # the agent hears how it went
        sent = OUTBOX.read_text(encoding="utf-8") if OUTBOX.exists() else ""
        return print(f"(outbox:\n{sent.strip()})" if sent else "(outbox: empty)")
    sys.exit("usage: approval.py ask <text>  ·  pending  ·  approve <id>  ·  reject <id> [why]  ·  reset")


if __name__ == "__main__":
    main(sys.argv[1:])
