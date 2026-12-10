"""MCP: the agent uses a Model Context Protocol server's tools, with approval for writes.

    python examples/mcp_tools.py ask "Add a note: buy milk"
    python examples/mcp_tools.py pending
    python examples/mcp_tools.py approve a-1f2e3d
    python examples/mcp_tools.py ask "What's on my notes?"
    python examples/mcp_tools.py reset

Each command is a separate process. The agent is connected to a notes server
(`examples/notes_server.py`, started over stdio). In the agent's code the server
is an object, `notes`, and its tools are methods: `notes.list_notes()`.

`list_notes` is marked read-only by the server, so it runs at once.
`add_note` isn't, so by default it needs your OK: the call is held, you're
asked in chat, and `approve` runs it (in a later process, as here).
"""

import os
import re
import shutil
import sys
from pathlib import Path

from plato import MCP, Agent, Chat, ScriptedModel, connect

HERE = Path(__file__).parent
WORKSPACE = HERE / "workspace" / "mcp"


def ask_stand_in(messages):
    """Add a note when asked to, otherwise read them."""
    text = re.search(r"User says: (.*)", messages[1]["content"]).group(1)
    note = re.match(r"(?i)add a note:\s*(.*)", text)
    if note:
        return f'print(notes.add_note(text={note.group(1)!r}))\nstop("Asked to add a note.")'
    return ('found = notes.list_notes()\nprint(found)\n'
            'items = [ln for ln in found.splitlines()[1:-1] if ln.strip() not in "[]"]\n'
            'reply("Your notes: " + ", ".join(ln.strip().strip(\'",\') for ln in items))\n'
            'stop("Read the notes.")')


STAND_IN = {  # what a scripted stand-in does for each command, without a real model
    "ask": ask_stand_in,
    "approve": 'reply("Done, the note is added.")\nstop("Note added after approval.")',
}


def model(command: str):
    if os.environ.get("PLATO_MODEL"):
        return connect(os.environ["PLATO_MODEL"])
    print("(no PLATO_MODEL: a scripted stand-in plays the model)")
    return ScriptedModel([STAND_IN[command]])


def make_agent(model_) -> Agent:
    notes = MCP("notes", command=sys.executable,
                args=[str(HERE / "notes_server.py"), str(WORKSPACE / "notes.json")])
    return Agent(WORKSPACE, model_, mcp=[notes], chat=Chat(on_message=lambda text: print("agent ›", text)))


def main(argv: list[str]) -> None:
    command, rest = (argv[0] if argv else "pending"), argv[1:]
    if command == "reset":
        shutil.rmtree(WORKSPACE, ignore_errors=True)
        return print("workspace cleared")
    if command == "pending":
        agent = make_agent(ScriptedModel([]))
        print(agent.approvals.render_pending() or "(nothing is waiting)")
        return agent.close()
    if command == "ask" and rest:
        agent = make_agent(model("ask"))
        print("you   ›", " ".join(rest))
        agent.send(" ".join(rest))
    elif command == "approve" and rest:
        agent = make_agent(model("approve"))
        print("you   › approve", rest[0])
        agent.decide(rest[0], True)  # runs the held MCP call now
    else:
        sys.exit("usage: mcp_tools.py ask <text>  ·  pending  ·  approve <id>  ·  reset")
    agent.wake()
    agent.close()


if __name__ == "__main__":
    main(sys.argv[1:])
