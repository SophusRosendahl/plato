# plato

An event-driven, code-first agent harness. The agent is dormant until something
it cares about happens, a chat message, a comment that tags it or a ticket
assigned to it. It also wakes when something it scheduled comes due.
It then wakes, acts by writing Python (one `run` tool; tools are
plain functions), plans into a todo list, and may only go dormant once every todo
is done, blocked on the user, or cancelled.

Smart model, dumb harness: the loop does lifecycle plumbing plus a few hard
guarantees, and nothing else.

| Guard | What it prevents |
|---|---|
| Open-todo stop guard | `stop()` with active todos is refused, so work isn't silently abandoned (bounded retries) |
| Silent-stop guard | Stopping on step 1 with new inbox items, no reply and no plan |
| Budget notice | Being cut off mid-thought by a step limit the model can't see |
| Circuit breaker | Repeated no-progress wakes burning budget forever: parks the items, tells the user once, caps later wakes |
| Failed-wake recovery | A model error losing the input: unacted input goes back to the inbox, the person is told once, `serve()` backs off |
| Approval | A tool marked `approval="ask"` running without a person's OK: the call is held, the person is asked through a channel, and it runs only when they approve |
| Spend limit | Runaway cost: `Limits(daily_tokens=..., daily_cost=..., price_per_mtok=(in, out))` is checked before every model call; over the limit, runs stop cleanly and new input waits, with one notice a day |

State is a folder of plain files (`memory.md`, `memory/facts.jsonl`, `todo.md`,
`daily_log.md`, `inbox.jsonl`, `schedules.json`, `skills/`, `approvals.json`, `channels/`, `files/`, `traces/`), so you can watch the agent think.

## Quick start

```bash
pip install -e '.[live,mcp,dev]'
pytest                                       # everything, on scripted models: no key needed

python examples/hello.py                     # small, copyable examples: see examples/README.md
python examples/memory.py tell "I'm Ada"     # …and they persist between runs
python examples/memory.py ask "What's my name?"

python -m demos.browser_chat                 # demos with a UI: chat with reply-to and reactions
python -m demos.comment_section              # a blog's comment section; tag @plato
python -m demos.ticket_board                 # no chat: assign tickets to the agent
```

Examples and demos run on a scripted or offline stand-in model until you point
them at a real one:

```bash
export PLATO_MODEL=anthropic:claude-opus-5-5   # and ANTHROPIC_API_KEY
```

See [`demos/README.md`](demos/README.md) for what to try in each.

In your own code, an always-on agent is a few lines:

```python
import threading
from plato import Agent, connect

agent = Agent("./workspace", connect("anthropic:claude-opus-5-5"))
threading.Thread(target=agent.serve, daemon=True).start()   # dormant until something arrives
agent.send("Plan a team offsite for 12 people in May")      # or any channel's events
```

## Connect a model

One string, `provider:model`, through two standard interfaces:

| Interface | Providers |
|---|---|
| **Anthropic Messages** (official SDK) | `anthropic:` (Claude). On Bedrock / Vertex AI / Foundry, pass that platform's client: `AnthropicModel(client=...)` |
| **OpenAI Chat Completions** | `openai:` `gemini:` `mistral:` `deepseek:` `xai:` `groq:` `together:` `fireworks:` `openrouter:` · a `litellm:` proxy (100+ providers) · local `ollama:` `lmstudio:` `vllm:` · or any base URL: `http://host:port/v1:model` |

```python
connect("anthropic:claude-opus-5-5")
connect("openrouter:meta-llama/llama-4-maverick")
connect("ollama:llama3.3")                    # local, no key
```

Each preset reads its usual key (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
`GEMINI_API_KEY`, …); `PLATO_API_KEY` / `PLATO_BASE_URL` override. A model is just
an object with `complete(messages, tool) -> ModelTurn`, so anything else is a
small adapter away.

The Claude adapter replays Claude's thinking blocks unchanged and uses
`tool_choice: auto` with a strict schema, because current Claude models reject
forced tool choice. Server-side refusal fallbacks are on by default
(`fallbacks="default"`; pass `fallbacks=None` to turn them off).

## Building blocks

Plato's core knows nothing about comments, email, tickets or any other product
concept. It gives you four blocks, and everything else is built from them.

| Block | What it is |
|---|---|
| **Gate** (`should_respond`, `Policy`, `Rule`) | A cheap, deterministic filter (no LLM) run on every event before a wake is spent. An **event** has a free-form **surface** (what kind: `chat`, `comment`, `status`…) and is about an **artifact** (a thread, a file, a ticket). Universal checks are fixed: not your own event, visible, addressed to you. Then your ordered `Rule`s decide by surface, op and actor type whether to wake and where the answer goes. No matching rule means no wake. The gate has no built-in rules at all. Every decision carries a reason, written to the trace. |
| **Inbox** (`Inbox`) | Events the gate let through, waiting for a wake, as a small file in the workspace that survives restarts. A wake takes exactly what it shows the agent; if it fails before acting, they go back. |
| **Channel** (`Channel`) | Every way in and out, chat included. Owns one or more artifact types and keeps its own `history` (the chat transcript, comment threads, ticket activity). Contributes gate rules, tools, a `→ Reply in:` hint, a context tail, guidance, an every-wake `context()` section, and `notify()`. A channel marked `answer_only_when_asked` has its actions held back on a wake where nothing arrived through it, so answers land where the question was asked. |
| **Tail parts** (`RecentEvents`, `PayloadField`, `FileReference`, `InReplyTo`) | Composable, bounded context an event brings into the wake, such as the recent thread, a quoted passage, the message being replied to, or a pointer to a file whose body is read on demand. |

```
person / app / webhook ──▶ channel.receive() ──▶ gate (your rules)
                                                    │ no: recorded in the channel, costs nothing
                                                    ▼ yes
                           inbox ──▶ wake: route to channel + tail + guidance
```

The agent's own replies are kept in the channel's history too, so each wake
shows the recent conversation from both sides.

### Schedules

The agent can set its own reminders and recurring jobs with its `schedule()`
tool ("remind me Friday", "check the build every hour"); your code can too:

```python
agent.schedule("09:00", "Summarise yesterday's tickets for the team.", every="1d")
agent.schedule("in 2h", "Check whether the deploy finished.")
```

When one comes due, its note goes straight into the inbox (it was decided when
it was set, so it skips the gate) and is answered in chat unless `answer=` names
another channel. Schedules are stored in the workspace, so they survive
restarts; one missed while nothing was running fires once on the next start,
and a repeating one then moves on to its next time. `serve()` sleeps until the
next one is due. Upcoming schedules are shown to the agent on every wake.

### Memory

Two kinds, so memory can grow without crowding the context:

- **Core memory** (`memory.md`) is shown on every wake: who the user is,
  standing preferences. The agent adds to it with `remember(fact, core=True)`.
  It has a size limit (`Config(core_memory_chars=4000)`); when it is full the
  agent is told so and decides what to drop with `forget()`.
- **Everything else is searched.** `remember(fact)` saves a fact to
  `memory/facts.jsonl`, and `recall(query)` searches those facts together with
  core memory, the agent's files, its full log and every channel's history.
  Each wake shows how many facts are saved, so the agent knows to look.

Search is keyword ranking (BM25), with no dependencies and no index to keep in
sync. To search another way, embeddings for instance, subclass `Recall`,
override `rank()` and pass `Agent(recall=...)`.

### Skills

A skill is a folder with a `SKILL.md`: front matter with a `name` and a one-line
`description`, then instructions. It's the standard format other agents use
(agentskills.io), so existing skills work as they are.

```python
agent = Agent("./workspace", model, skills=["./skills"])   # a folder of skill folders
```

The agent sees every skill's name and description on each wake and reads the
instructions with `read_skill(name)` only when a task matches, so a big library
costs little context. Two plato additions:

- **Skills with code.** A skill may include `skill.py`; `use_skill(name)` loads
  its functions straight into the agent's namespace, so a skill can hand over
  working code, not only instructions about code.
- **The agent writes its own.** After working something out, it can save it with
  `write_skill(name, description, instructions, code=None)` under `skills/` in
  its workspace. Skills you ship are read-only to it.

### Approval

Some tools shouldn't run on the agent's say-so alone:

```python
@tool(approval="ask")
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email."""

agent = Agent("./workspace", model, tools=[send_email],
              approval={"web_fetch": "deny"})   # set or override per tool: allow · ask · deny
```

The agent is dormant between wakes, so approval can't block. When it calls
`send_email`, the call is held in `approvals.json` and returns at once; the
person is asked through the channel the work came in on (chat posts "Approval
needed (a-1f2e3d): send_email(...)"); then `agent.decide(id, approve=...)`,
from a button, `/approve a-1f2e3d` in `plato chat`, or your own code, runs the
call or not. Either way the decision, with the result, comes back to the
agent's inbox and wakes it. Held calls survive restarts.

Approval holds calls made through tools. The executor is not a sandbox, so it
is a real control for actions whose credentials live in your tool (sending
email, posting to an API), not for what the agent's Python can do directly.

### MCP servers

```python
from plato import MCP

github = MCP("github", url="https://api.githubcopilot.com/mcp/",
             headers={"Authorization": f"Bearer {token}"})
files = MCP("files", command="npx", args=["-y", "@modelcontextprotocol/server-filesystem", "./docs"])
agent = Agent("./workspace", model, mcp=[github, files])
```

In the agent's code each server is an object and its tools are methods:
`github.list_issues(owner="acme", repo="app")`. A server can have dozens of
tools, so the catalogue lists only their names; `mcp_help("github",
"create_issue")` gives a tool's description and arguments when the agent needs
them. Results come wrapped as data, not instructions (they can hold text
anyone wrote), and capped in size.

Writes go through approval by default: tools the server marks read-only run at
once, every other tool needs a person's OK. Override per server or per tool:
`MCP(..., approval="allow")` or `approval={"create_issue": "ask", "delete_repo":
"deny"}`. Needs `pip install 'plato[mcp]'`.

### HTTP API

Run an agent as a service other programs talk to:

```bash
PLATO_TOKEN=… plato serve myapp:agent --port 8765   # myapp.py defines `agent`
```

Plain JSON over HTTP (standard library only, bearer token, localhost-only
without one): send chat messages or any channel's events (the reply says
whether the gate woke the agent, and why), read channel history, the inbox,
todos, usage, schedules and pending approvals, decide approvals, and follow
everything the agent does live on `GET /stream` (server-sent events). Every
route is listed in `plato/server.py`; `plato.client.PlatoClient` wraps them:

```python
from plato.client import PlatoClient

c = PlatoClient("http://127.0.0.1:8765", token="…")
c.chat("Plan the offsite")
for ev in c.stream():
    if ev["kind"] == "channel_reply":
        print(ev["text"])
```

### Chat is just another channel

Chat is built in, since most agents need somewhere to talk, but the harness
doesn't special-case it. `plato/chat.py` is an ordinary `Channel` and the
reference example for writing one:

- one `thread` artifact; replies carry `parent_id`, reactions are `reaction` events
- `Rule("chat", True, answer="chat")`; reactions never wake unless you pass `wake_on=("❓",)`
- `reply()`, `ask_user()` and `react()` as its tools
- the recent conversation (with reactions) as its every-wake `context()`
- `notify()` for messages from the harness itself
- `answer_only_when_asked`, so a comment-only wake can't leak a chat reply

```python
Agent(ws, model)                                   # chat installed by default
Agent(ws, model, chat=Chat(recall=4, on_message=print))
Agent(ws, model, channels=[Tickets()], chat=False) # an agent that only works tickets
```

## Add a tool

A tool is a plain Python function. Give it to the agent explicitly:

```python
from plato import Agent, connect, tool

@tool(group="Weather")
def forecast(city: str, days: int = 1) -> str:
    """Get the weather forecast for a city.

    Args:
        city: The city name, e.g. "Oslo".
        days: How many days ahead, 1 to 7.
    """
    ...

agent = Agent("./workspace", connect("anthropic:claude-opus-5-5"), tools=[forecast])
```

The model sees it in its catalogue exactly as written, with no schema to keep in sync:

```
  -- Weather --
  forecast(city: str, days: int = 1) -> str  Get the weather forecast for a city.
      city: The city name, e.g. "Oslo".
      days: How many days ahead, 1 to 7.
```

`@tool` is optional: it only sets a name or group. A name used twice, for
instance a tool called `write_file` next to the built-in one, is an error that
names both sources rather than a silent override. Tools must be plain (not
`async`) functions.

## Add an input: a channel

A channel is one small class. [`examples/add_a_channel.py`](examples/add_a_channel.py)
builds an email inbox from scratch:

```python
class EmailInbox(Channel):
    name = "email"
    artifact_types = ("email",)                          # each correspondent is an artifact
    gate_rules = (Rule("message", True, actor_type="human"),)   # a person's email wakes the agent
    tail_parts = (PayloadField("subject", "Subject: {value}"),  # context the email brings along
                  RecentEvents(surfaces=("message",), limit=4))

    def deliver(self, sender, subject, body):            # call this from your mail webhook
        return self.receive(f"email:{sender}", "email", "message", body,
                            actor_id=sender, sender=sender, subject=subject)

    def tools(self):                                     # send_email(to, subject, body)
        ...                                              # → self.act(...) records the reply

    def reply_hint(self, item):                          # where the agent answers
        return f"send_email(to={item.meta['sender']!r}, subject=..., body='...')"
```

[`demos/README.md`](demos/README.md) walks through bigger ones: a comment
section, and a ticket board where the agent works with no chat at all.

## Repository layout

```
plato/            the harness
  agent.py          the wake loop, guards, serve(), failure recovery
  inbox.py          events and the inbox      history.py a channel's own history
  schedule.py       schedules: once or on repeat, stored in the workspace
  memory.py         core memory, saved facts, recall() search
  skills.py         SKILL.md skills: a library you ship + the agent's own
  approval.py       held tool calls and the decisions on them
  mcp_client.py     MCP servers as objects in the agent's namespace
  server.py         the HTTP API (plato serve)  client.py its Python client
  should_respond.py the gate: universal checks + your rules
  channels.py       Channel base class      chat.py   the built-in chat channel
  tails.py          tail parts              tools.py  @tool registry
  executor.py       runs the agent's Python workspace.py files, todos, memory
  model.py          ModelTurn, OpenAI-compatible adapter, ScriptedModel
  anthropic_model.py Claude adapter         connect.py "provider:model"
  prompts/          every prompt, as Markdown
examples/         small runnable examples, one task each (see examples/README.md)
demos/            three demos with a UI (see demos/README.md)
tests/            all of the above, on scripted models
```

## Status and caveats

Early and moving fast. In particular:

- The executor runs `exec()` in-process. It is **not a sandbox**. A
  subprocess/Docker/E2B executor with the same `run(code)` shape is next.
- Approval holds tool calls, not arbitrary code (see Approval above).
- No LLM history compaction, only a message-count trim.
- The test suite runs on scripted models; behaviour against live models is
  checked by hand, not yet by evals.

## License

Apache License 2.0: see [`LICENSE`](LICENSE). You may use, change and
redistribute plato, including commercially, as long as you keep the license and
[`NOTICE`](NOTICE) and mark files you changed.
