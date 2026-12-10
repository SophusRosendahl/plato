"""Add a tool: any Python function the agent can call from its code.

    python examples/add_a_tool.py "Do I need an umbrella in Oslo tomorrow?"

`@tool` marks the function; `Agent(tools=[...])` gives it to the agent. Its
signature (with type hints), docstring and `Args:` become the tool's entry in the
catalogue the model sees. There is no schema to keep in sync.
"""

import os
import sys
from pathlib import Path

from plato import Agent, Chat, ScriptedModel, connect, tool

WORKSPACE = Path(__file__).parent / "workspace" / "add_a_tool"


@tool(group="Weather")
def forecast(city: str, days: int = 1) -> str:
    """Get the weather forecast for a city.

    Args:
        city: The city name, e.g. "Oslo".
        days: How many days ahead, 1 to 7.
    """
    return f"{city}: rain likely tomorrow, 4–7 °C"  # a real tool would call a weather API


def model():
    if os.environ.get("PLATO_MODEL"):
        return connect(os.environ["PLATO_MODEL"])
    print("(no PLATO_MODEL: a scripted stand-in plays the model)\n")
    return ScriptedModel(['f = forecast("Oslo")\n'
                          'reply(f"{f}. Yes, take an umbrella.")\n'
                          'stop("Answered with the forecast.")'])


def main(argv: list[str]) -> None:
    text = " ".join(argv) or "Do I need an umbrella in Oslo tomorrow?"
    agent = Agent(WORKSPACE, model(), tools=[forecast],
                  chat=Chat(on_message=lambda reply: print("agent ›", reply)))
    print("you   ›", text)
    agent.send(text)
    agent.wake()


if __name__ == "__main__":
    main(sys.argv[1:])
