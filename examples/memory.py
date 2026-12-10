"""Persistent memory: a small core the agent always sees, and the rest searched when needed.

    python examples/memory.py tell "I'm Ada. I'm vegetarian and I prefer metric units."
    python examples/memory.py ask "Suggest a dinner for Saturday"
    python examples/memory.py note "My sister Ines visits on 14 March"
    python examples/memory.py note "The car is due for its service in May"
    python examples/memory.py find "When is Ines coming?"
    python examples/memory.py show
    python examples/memory.py reset

Each command is a separate process. Two kinds of memory:

- **Core memory** (`memory.md`) is shown to the agent on every wake, so `ask`
  already knows what `tell` taught it. The agent saves to it with
  `remember(fact, core=True)`, for the few things it needs every time. It has a
  size limit.
- **Everything else is searched.** `remember(fact)` saves a fact to
  `memory/facts.jsonl`; `recall(query)` searches those facts together with the
  agent's files, its log and past conversations.
"""

import os
import re
import shutil
import sys
from pathlib import Path

from plato import Agent, Chat, ScriptedModel, connect

WORKSPACE = Path(__file__).parent / "workspace" / "memory"


def user_text(messages) -> str:
    return re.search(r"User says: (.*)", messages[1]["content"]).group(1)


def recall_stand_in(messages):
    """Answer from the core memory the agent was shown, which proves the facts
    from the earlier run reached this one."""
    core = re.search(r"--- memory ---\n(.*?)\n\n---", messages[1]["content"], re.S).group(1)
    core = "\n".join(ln for ln in core.splitlines() if ln.startswith("- "))
    return f'reply({("From memory: " + " ".join(core.split()))!r})\nstop("Answered from memory.")'


def note_stand_in(messages):
    return f'print(remember({user_text(messages)!r}))\nreply("Noted.")\nstop("Saved a fact.")'


def find_stand_in(messages):
    """Search, then answer with the best match."""
    return (f'found = recall({user_text(messages)!r}, limit=1)\n'
            'reply("I found: " + found)\nstop("Answered from a search.")')


STAND_IN = {  # what a scripted stand-in does for each command, without a real model
    "tell": 'remember("The user is called Ada.", core=True)\n'
            'remember("Ada is vegetarian and prefers metric units.", core=True)\n'
            'reply("Got it, I will remember that.")\nstop("Saved facts about Ada.")',
    "ask": recall_stand_in,
    "note": note_stand_in,
    "find": find_stand_in,
}


def model(command: str):
    if os.environ.get("PLATO_MODEL"):
        return connect(os.environ["PLATO_MODEL"])
    print("(no PLATO_MODEL: a scripted stand-in plays the model)")
    return ScriptedModel([STAND_IN[command]])


def show() -> None:
    core, facts = WORKSPACE / "memory.md", WORKSPACE / "memory" / "facts.jsonl"
    print("core memory (memory.md, shown on every wake):")
    print(core.read_text(encoding="utf-8").strip() if core.exists() and core.read_text().strip() else "(empty)")
    print("\nsaved facts (memory/facts.jsonl, searched with recall):")
    print(facts.read_text(encoding="utf-8").strip() if facts.exists() and facts.read_text().strip() else "(none)")


def main(argv: list[str]) -> None:
    command, text = (argv[0] if argv else "show"), " ".join(argv[1:])
    if command == "show":
        return show()
    if command == "reset":
        shutil.rmtree(WORKSPACE, ignore_errors=True)
        return print("workspace cleared")
    if command not in STAND_IN:
        sys.exit("usage: memory.py tell|ask|note|find <text>  ·  show  ·  reset")
    agent = Agent(WORKSPACE, model(command), chat=Chat(on_message=lambda reply: print("agent ›", reply)))
    print("you   ›", text or command)
    agent.send(text or command)
    agent.wake()


if __name__ == "__main__":
    main(sys.argv[1:])
