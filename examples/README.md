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
| [`api.py`](api.py) | `python examples/api.py` | The agent as an HTTP service: send a message with the client and follow its work on the live event stream |
| [`documents.py`](documents.py) | see below | Documents the agent writes persist between runs |
| [`memory.py`](memory.py) | see below | Core memory the agent always sees, plus saved facts it finds again with `recall()`, across runs |
| [`schedules.py`](schedules.py) | see below | The agent sets a reminder in one run; it fires in the next |
| [`approval.py`](approval.py) | see below | A tool that waits for your OK; approve or reject it later, from another process |
| [`mcp_tools.py`](mcp_tools.py) | see below | An MCP server's tools ([`notes_server.py`](notes_server.py)): reads run at once, writes wait for approval. Needs `pip install mcp` |
| [`skills.py`](skills.py) | see below | A skill you ship ([`skill_library/`](skill_library)) and one the agent writes itself, used in a later run |

## Across runs: documents, memory, schedules, skills, approval, MCP

Each command below is a separate process, so what carries over is what is
actually stored in the agent's workspace (`examples/workspace/`).

```bash
python examples/documents.py write "Draft a packing list for 3 days in Oslo in December"
python examples/documents.py revise "Add rain gear"     # reads and edits what the first run wrote
python examples/documents.py show                       # the document, as stored
python examples/documents.py reset

python examples/memory.py tell "I'm Ada. I'm vegetarian and I prefer metric units."
python examples/memory.py ask "Suggest a dinner for Saturday"   # already knows who you are
python examples/memory.py note "My sister Ines visits on 14 March"
python examples/memory.py note "The car is due for its service in May"
python examples/memory.py find "When is Ines coming?"            # searches what it saved
python examples/memory.py show                                  # both kinds, as stored
python examples/memory.py reset

python examples/schedules.py set "Remind me to stretch in a few seconds"   # then exits
python examples/schedules.py list                                          # schedules.json, as stored
python examples/schedules.py run        # a new process: sleeps until it's due, then the agent answers
python examples/schedules.py reset

python examples/skills.py list                                   # the shipped unit-convert skill
python examples/skills.py ask "How many km is 26.2 miles?"       # loads its code with use_skill()
python examples/skills.py teach "Add 10% tip, then split evenly" # the agent writes a skill
python examples/skills.py ask "Split 87.50 between 3 people"     # a new process uses it
python examples/skills.py reset

python examples/approval.py ask "Email Ada the agenda for Monday"   # held, not sent
python examples/approval.py pending
python examples/approval.py approve a-1f2e3d    # sends it; or: reject a-1f2e3d "Not yet"
python examples/approval.py reset

python examples/mcp_tools.py ask "Add a note: buy milk"     # an MCP write: held for approval
python examples/mcp_tools.py pending
python examples/mcp_tools.py approve a-1f2e3d               # runs it on the MCP server
python examples/mcp_tools.py ask "What's on my notes?"      # an MCP read: runs at once
python examples/mcp_tools.py reset
```

Documents are ordinary files in the workspace's `files/` folder, which the agent
reads and changes with its file tools. Core memory is `memory.md`: the agent adds to
it with `remember(fact, core=True)`, and it is shown on every wake. Other facts
go to `memory/facts.jsonl` with `remember(fact)` and come back through
`recall(query)`, which also searches files, the log and past conversations. A schedule is a line in `schedules.json`: when it comes due its note
arrives in the agent's inbox, so it can be set in one process and fire in another.
