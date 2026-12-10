"""Hello, plato: connect a model, send a message, let the agent answer.

    python examples/hello.py "What's a good name for a pet owl?"

With PLATO_MODEL set (e.g. anthropic:claude-opus-5-5) a real model answers.
Without it, a scripted stand-in plays the model's part so you can see the flow.
"""

import os
import sys
from pathlib import Path

from plato import Agent, Chat, ScriptedModel, connect

WORKSPACE = Path(__file__).parent / "workspace" / "hello"


def model():
    if os.environ.get("PLATO_MODEL"):
        return connect(os.environ["PLATO_MODEL"])
    print("(no PLATO_MODEL: a scripted stand-in plays the model)\n")
    return ScriptedModel(['reply("Hello! I am a scripted stand-in; set PLATO_MODEL for a real answer.")\n'
                          'stop("Greeted the user.")'])


def main(argv: list[str]) -> None:
    text = " ".join(argv) or "Hello!"
    agent = Agent(WORKSPACE, model(), chat=Chat(on_message=lambda reply: print("agent ›", reply)))
    print("you   ›", text)
    agent.send(text)  # the message goes into the agent's inbox
    agent.wake()      # the agent wakes, answers, and goes dormant again


if __name__ == "__main__":
    main(sys.argv[1:])
