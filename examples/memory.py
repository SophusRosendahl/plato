"""Persistent memory: what the agent learns about you survives between runs.

    python examples/memory.py tell "I'm Ada. I'm vegetarian and I prefer metric units."
    python examples/memory.py ask "Suggest a dinner for Saturday"
    python examples/memory.py show
    python examples/memory.py reset

Each command is a separate process. The agent saves durable facts with its
`remember()` tool into `memory.md` in its workspace, and that file is shown to
it on every wake, so the second run already knows what the first one learned.
"""

import os
import re
import shutil
import sys
from pathlib import Path

from plato import Agent, Chat, ScriptedModel, connect

WORKSPACE = Path(__file__).parent / "workspace" / "memory"


def recall_stand_in(messages):
    """Without a real model: answer from the memory the agent was shown, which
    proves the facts from the earlier run reached this one."""
    context = messages[1]["content"]
    memory = re.search(r"--- memory ---\n(.*?)\n\n---", context, re.S).group(1)
    return f'reply({("From memory: " + " ".join(memory.split()))!r})\nstop("Answered from memory.")'


STAND_IN = {  # what a scripted stand-in does for each command, without a real model
    "tell": 'remember("The user is called Ada.")\n'
            'remember("Ada is vegetarian and prefers metric units.")\n'
            'reply("Got it, I will remember that.")\nstop("Saved facts about Ada.")',
    "ask": recall_stand_in,
}


def model(command: str):
    if os.environ.get("PLATO_MODEL"):
        return connect(os.environ["PLATO_MODEL"])
    print("(no PLATO_MODEL: a scripted stand-in plays the model)")
    return ScriptedModel([STAND_IN[command]])


def main(argv: list[str]) -> None:
    command, text = (argv[0] if argv else "show"), " ".join(argv[1:])
    if command == "show":
        memory = WORKSPACE / "memory.md"
        return print(memory.read_text(encoding="utf-8").strip() if memory.exists() else "(memory is empty)")
    if command == "reset":
        shutil.rmtree(WORKSPACE, ignore_errors=True)
        return print("workspace cleared")
    if command not in STAND_IN:
        sys.exit("usage: memory.py tell|ask <text>  ·  show  ·  reset")
    agent = Agent(WORKSPACE, model(command), chat=Chat(on_message=lambda reply: print("agent ›", reply)))
    print("you   ›", text or command)
    agent.send(text or command)
    agent.wake()


if __name__ == "__main__":
    main(sys.argv[1:])
