# Examples

Small, single-file examples, one task each. Run them from the repo root after
`pip install -e .`. Without a model key, a scripted stand-in plays the model's
part (each example says so); set `PLATO_MODEL` (e.g. `anthropic:claude-opus-5-5`)
for a real one. Every example is tested in CI by running it exactly like this.

| Example | Run | What it shows |
|---|---|---|
| [`hello.py`](hello.py) | `python examples/hello.py "What's a good name for an owl?"` | Connect a model, send a message, get an answer |
| [`add_a_tool.py`](add_a_tool.py) | `python examples/add_a_tool.py` | A plain Python function as a tool the agent calls |
| [`add_a_channel.py`](add_a_channel.py) | `python examples/add_a_channel.py` | A new way in and out (an email inbox) as one small class: a gate rule, a tool, context |
| [`always_on.py`](always_on.py) | `python examples/always_on.py` | The agent running in the background with a spend limit; type while it thinks and follow-ups join the same run |
| [`documents.py`](documents.py) | see below | Documents the agent writes persist between runs |
| [`memory.py`](memory.py) | see below | What the agent learns about you persists between runs |
| [`schedules.py`](schedules.py) | see below | The agent sets a reminder in one run; it fires in the next |

## Documents, memory and schedules, across runs

Each command below is a separate process, so what carries over is what is
actually stored in the agent's workspace (`examples/workspace/`).

```bash
python examples/documents.py write "Draft a packing list for 3 days in Oslo in December"
python examples/documents.py revise "Add rain gear"     # reads and edits what the first run wrote
python examples/documents.py show                       # the document, as stored
python examples/documents.py reset

python examples/memory.py tell "I'm Ada. I'm vegetarian and I prefer metric units."
python examples/memory.py ask "Suggest a dinner for Saturday"   # already knows who you are
python examples/memory.py show                                  # memory.md, as stored
python examples/memory.py reset

python examples/schedules.py set "Remind me to stretch in a few seconds"   # then exits
python examples/schedules.py list                                          # schedules.json, as stored
python examples/schedules.py run        # a new process: sleeps until it's due, then the agent answers
python examples/schedules.py reset
```

Documents are ordinary files in the workspace's `files/` folder, which the agent
reads and changes with its file tools. Memory is `memory.md`: the agent adds
durable facts with its `remember()` tool, and the file is shown to it on every
wake. A schedule is a line in `schedules.json`: when it comes due its note
arrives in the agent's inbox, so it can be set in one process and fire in another.
