"""Skills: know-how the agent loads when a task calls for it, shipped or self-written.

    python examples/skills.py list
    python examples/skills.py ask "How many km is a marathon (26.2 miles)?"
    python examples/skills.py teach "Here's how we split bills: add 10% tip, then split evenly"
    python examples/skills.py ask "Split 87.50 between 3 people"
    python examples/skills.py reset

Each command is a separate process.

- `examples/skill_library/unit-convert/` is a skill **you ship**: a `SKILL.md`
  (the standard format: name, description, instructions) plus a `skill.py`.
  The agent sees its one-line description on every wake; for a matching task it
  calls `use_skill("unit-convert")`, which loads `convert()` into its namespace.
- `teach` has the agent **write its own skill** with `write_skill(...)`, saved
  under `skills/` in its workspace. The next `ask` is a new process, and the
  agent finds the skill listed and uses it.
"""

import os
import re
import shutil
import sys
from pathlib import Path

from plato import Agent, Chat, ScriptedModel, connect

HERE = Path(__file__).parent
WORKSPACE = HERE / "workspace" / "skills"
LIBRARY = HERE / "skill_library"

SPLIT_BILL_CODE = '''
def split_bill(total: float, people: int, tip: float = 0.10) -> float:
    """Each person's share: total plus tip, split evenly, rounded up to the cent."""
    import math
    return math.ceil(total * (1 + tip) / people * 100) / 100
'''


def ask_stand_in(messages):
    """Pick a skill from the list shown on this wake and use it."""
    context = messages[1]["content"]
    question = re.search(r"User says: (.*)", context).group(1)
    numbers = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", question)]
    if "split-bill" in context and "split" in question.lower():
        return ('use_skill("split-bill")\n'
                f'share = split_bill({numbers[0]}, {int(numbers[1])})\n'
                f'reply(f"With the 10% tip, that\'s {{share:.2f}} each ({numbers[0]:.2f} between {int(numbers[1])}).")\n'
                'stop("Split a bill with my split-bill skill.")')
    return ('use_skill("unit-convert")\n'
            f'km = convert({numbers[-1]}, "mi", "km")\n'
            f'reply(f"{numbers[-1]} mi is {{km:.2f}} km.")\n'
            'stop("Converted units with the unit-convert skill.")')


STAND_IN = {  # what a scripted stand-in does for each command, without a real model
    "ask": ask_stand_in,
    "teach": (
        'print(write_skill("split-bill",\n'
        '    "Split a restaurant bill: add a 10% tip, then share it evenly. Use whenever asked to split a bill.",\n'
        '    "1. use_skill(\\"split-bill\\")\\n2. split_bill(total, people) gives each share.\\n'
        '3. Say the share and that it includes the tip.",\n'
        f'    code={SPLIT_BILL_CODE!r}))\n'
        'reply("Got it. I saved that as a skill, so I will split bills that way from now on.")\n'
        'stop("Wrote the split-bill skill.")'
    ),
}


def model(command: str):
    if os.environ.get("PLATO_MODEL"):
        return connect(os.environ["PLATO_MODEL"])
    print("(no PLATO_MODEL: a scripted stand-in plays the model)")
    return ScriptedModel([STAND_IN[command]])


def make_agent(model_) -> Agent:
    return Agent(WORKSPACE, model_, skills=[LIBRARY],
                 chat=Chat(on_message=lambda reply: print("agent ›", reply)))


def main(argv: list[str]) -> None:
    command, text = (argv[0] if argv else "list"), " ".join(argv[1:])
    if command == "reset":
        shutil.rmtree(WORKSPACE, ignore_errors=True)
        return print("workspace cleared")
    if command == "list":
        agent = make_agent(ScriptedModel([]))
        for s in agent.skills.all():
            print(f"{s.name:<14} ({s.source})  {s.description}")
        return None
    if command not in STAND_IN:
        sys.exit("usage: skills.py list  ·  ask <question>  ·  teach <how>  ·  reset")
    agent = make_agent(model(command))
    print("you   ›", text or command)
    agent.send(text or command)
    agent.wake()


if __name__ == "__main__":
    main(sys.argv[1:])
