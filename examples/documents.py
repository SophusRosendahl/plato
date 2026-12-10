"""Document storage: the agent writes documents that persist between runs.

    python examples/documents.py write "Draft a packing list for 3 days in Oslo in December"
    python examples/documents.py revise "Add rain gear"
    python examples/documents.py show
    python examples/documents.py reset

Each command is a separate process. The agent's documents live as ordinary
files in its workspace (`files/`), which it reads and changes with its file
tools, so the second run picks up exactly what the first one wrote.
"""

import os
import shutil
import sys
from pathlib import Path

from plato import Agent, Chat, ScriptedModel, connect

WORKSPACE = Path(__file__).parent / "workspace" / "documents"

STAND_IN = {  # what a scripted stand-in does for each command, without a real model
    "write": 'write_file("packing-list.md", "# Packing list: Oslo, 3 days in December\\n\\n'
             '- warm coat\\n- hat and gloves\\n- wool socks\\n")\n'
             'reply("Wrote packing-list.md.")\nstop("Drafted the packing list.")',
    "revise": 'doc = read_file("packing-list.md")\n'
              'append_file("packing-list.md", "- rain jacket\\n- small umbrella\\n")\n'
              'reply(f"Added rain gear to packing-list.md (it had {len(doc.splitlines())} lines).")\n'
              'stop("Revised the packing list.")',
}


def model(command: str):
    if os.environ.get("PLATO_MODEL"):
        return connect(os.environ["PLATO_MODEL"])
    print("(no PLATO_MODEL: a scripted stand-in plays the model)")
    return ScriptedModel([STAND_IN[command]])


def show() -> None:
    files = sorted((WORKSPACE / "files").rglob("*")) if (WORKSPACE / "files").exists() else []
    docs = [f for f in files if f.is_file()]
    if not docs:
        print("(no documents yet)")
    for f in docs:
        print(f"── {f.relative_to(WORKSPACE / 'files')} ──\n{f.read_text(encoding='utf-8')}")


def main(argv: list[str]) -> None:
    command, request = (argv[0] if argv else "show"), " ".join(argv[1:])
    if command == "show":
        return show()
    if command == "reset":
        shutil.rmtree(WORKSPACE, ignore_errors=True)
        return print("workspace cleared")
    if command not in STAND_IN:
        sys.exit("usage: documents.py write|revise <request>  ·  show  ·  reset")
    agent = Agent(WORKSPACE, model(command), chat=Chat(on_message=lambda reply: print("agent ›", reply)))
    print("you   ›", request or command)
    agent.send(request or command)
    agent.wake()
    print()
    show()


if __name__ == "__main__":
    main(sys.argv[1:])
