"""Schedules: the agent sets a reminder, and it comes back later, even after a restart.

    python examples/schedules.py set "Remind me to stretch in a few seconds"
    python examples/schedules.py list
    python examples/schedules.py run        # waits for the next one, then the agent answers
    python examples/schedules.py reset

Each command is a separate process. `set` ends right after the agent has used
its `schedule()` tool: nothing is left running. The schedule is stored in
`schedules.json` in the workspace, and `run` starts the agent again, which sleeps
until the time comes. Then the note arrives in the agent's inbox like a message
would, and it answers in chat. Had `run` started late, the missed reminder would
fire straight away.
"""

import os
import re
import shutil
import sys
import threading
from pathlib import Path

from plato import Agent, Chat, ScriptedModel, connect

WORKSPACE = Path(__file__).parent / "workspace" / "schedules"


def remind_stand_in(messages):
    """Without a real model: say the note that came due."""
    note = re.search(r"is due[^:]*: (.*)", messages[1]["content"]).group(1)
    return f'reply({("Reminder: " + note)!r})\nstop("Delivered a reminder.")'


STAND_IN = {  # what a scripted stand-in does for each command, without a real model
    "set": 'print(schedule("in 3s", "Tell the user it is time to stand up and stretch."))\n'
           'reply("Sure, I will remind you in a few seconds.")\nstop("Set a stretch reminder.")',
    "run": remind_stand_in,
}


def model(command: str):
    if os.environ.get("PLATO_MODEL"):
        return connect(os.environ["PLATO_MODEL"])
    print("(no PLATO_MODEL: a scripted stand-in plays the model)")
    return ScriptedModel([STAND_IN[command]])


def make_agent(command: str, on_event=None) -> Agent:
    return Agent(WORKSPACE, model(command), on_event=on_event,
                 chat=Chat(on_message=lambda reply: print("agent ›", reply, flush=True)))


def main(argv: list[str]) -> None:
    command, text = (argv[0] if argv else "list"), " ".join(argv[1:])
    if command == "reset":
        shutil.rmtree(WORKSPACE, ignore_errors=True)
        return print("workspace cleared")
    if command == "list":
        agent = Agent(WORKSPACE, ScriptedModel([]))
        return print("\n".join(s.render() for s in agent.schedules.all()) or "(no schedules)")
    if command == "set":
        agent = make_agent("set")
        print("you   ›", text or "Remind me to stretch in a few seconds")
        agent.send(text or "Remind me to stretch in a few seconds")
        agent.wake()
        return print("\n".join(s.render() for s in agent.schedules.all()) or "(it set no schedule)")
    if command == "run":
        answered = threading.Event()
        agent = make_agent("run", on_event=lambda kind, data: kind == "end" and answered.set())
        nxt = agent.schedules.next_due()
        if nxt is None:
            return print("(no schedules: run `set` first)")
        print(f"waiting until {nxt:%H:%M:%S} …", flush=True)
        stop = threading.Event()
        threading.Thread(target=agent.serve, kwargs={"stop": stop, "poll": 1.0}, daemon=True).start()
        answered.wait(timeout=600)
        stop.set()
        return None
    sys.exit("usage: schedules.py set <text>  ·  list  ·  run  ·  reset")


if __name__ == "__main__":
    main(sys.argv[1:])
