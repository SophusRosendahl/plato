"""Always on: the agent runs in the background and sleeps until something arrives.

    python examples/always_on.py

Type messages; keep typing while it thinks, and follow-ups join the run it's
already doing. This is the shape of embedding plato in your own app: start
`agent.serve()` in a thread, and feed it events from wherever they come from.
A spend limit caps model use (here, 200,000 tokens a day).
"""

import os
import re
import threading
import time
from pathlib import Path

from plato import Agent, Chat, Limits, ScriptedModel, connect

WORKSPACE = Path(__file__).parent / "workspace" / "always_on"


def stand_in(messages):
    """Without a real model: acknowledge, 'think' for a moment, then answer
    everything said so far, so you can see follow-ups join the same run."""
    time.sleep(1.5)  # type a follow-up now
    steps_done = sum(m["role"] == "tool" for m in messages)
    if steps_done == 0:
        return 'reply("Thinking…")'
    if steps_done == 1:
        return 'print("working on it")'  # a model doing real work takes steps like this
    said = re.findall(r"User says: (.*)", "\n".join(str(m["content"]) for m in messages if m["role"] == "user"))
    return f'reply({("Got: " + " / ".join(said))!r})\nstop("Answered.")'


def model():
    if os.environ.get("PLATO_MODEL"):
        return connect(os.environ["PLATO_MODEL"])
    print("(no PLATO_MODEL: a scripted stand-in plays the model)")
    return ScriptedModel([], default=stand_in)


def main() -> None:
    agent = Agent(WORKSPACE, model(), limits=Limits(daily_tokens=200_000),
                  chat=Chat(on_message=lambda reply: print("agent ›", reply, flush=True)))
    stop = threading.Event()
    threading.Thread(target=agent.serve, kwargs={"stop": stop}, daemon=True).start()
    print("Type a message (Ctrl-D to quit).")
    try:
        while True:
            text = input().strip()
            if text:
                agent.send(text)  # into the inbox; serve() wakes the agent
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        stop.set()


if __name__ == "__main__":
    main()
