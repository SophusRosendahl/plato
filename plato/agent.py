"""The harness: wake → run code step by step → stop → dormant.

Smart model, dumb harness. The loop does lifecycle plumbing and a few hard
guarantees; every judgment (what to do, whether to plan, what to say) is the
model's. The guarantees, each of which exists because of a real failure:

- **Open-todo stop guard.** `stop()` is refused while any todo is still active,
  so work can't be silently abandoned. Bounded by `max_stop_rejections` so a
  confused model ends gracefully instead of thrashing.
- **Silent-stop guard.** Stopping on the first step with new inbox items, no
  reply and no plan is refused once — the user would otherwise get nothing.
- **Budget notice.** The step limit is invisible to a model, so it is told
  shortly before it runs out and can land the work instead of being cut off.
- **Schedules.** A schedule that comes due is put straight into the inbox
  (it was decided when it was set, so it skips the gate) and wakes the agent.

- **Circuit breaker.** A run that hits the step limit with no durable progress
  (no todo resolved, no file written) counts as a no-progress wake. After K in a
  row on the same todos, the items are parked as blocked, the user is told once,
  and later wakes on that unchanged set get a small step budget.
"""

from __future__ import annotations

import functools
import inspect
import json
import re
import threading
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from plato.approval import Approval, Approvals, render_call
from plato.channels import Channel
from plato.chat import Chat
from plato.context import (
    build_system_prompt,
    build_tool_schema,
    build_wake_context,
    render,
    render_inbox,
)
from plato.inbox import Event, Inbox
from plato.executor import Executor, StopRun, uncaptured
from plato.mcp_client import MCP, ServerHandle
from plato.memory import Memory, Recall
from plato.model import Model
from plato.schedule import Schedule, Schedules
from plato.skills import Skills
from plato.should_respond import ArtifactView, Decision, Participant, Policy, should_respond
from plato.tools import ToolRegistry
from plato.usage import Limits, Usage
from plato.workspace import InboxItem, Workspace


@dataclass
class Config:
    max_steps: int = 30
    max_stop_rejections: int = 5
    breaker_max_wakes: int = 3
    breaker_paused_steps: int = 8
    wrap_up_steps: int = 5
    history_max_messages: int = 40
    output_cap: int = 8_000
    core_memory_chars: int = 4_000


@dataclass
class WakeResult:
    outcome: str  # stopped | stop_guard_exhausted | budget_exhausted | stuck | error | over_limit
    steps: int
    actions: list[dict] = field(default_factory=list)  # what the agent did in each channel
    summary: str = ""
    trace_path: Path | None = None

    @property
    def replies(self) -> list[str]:
        """What the agent said in chat on this wake."""
        return [a["text"] for a in self.actions if a["channel"] == "chat"]


def trim_history(messages: list[dict], keep: int) -> list[dict]:
    """Keep the system message + roughly the last `keep` messages, never starting
    on an orphaned tool result and preferring to start on a user turn."""
    if keep < 1 or len(messages) - 1 <= keep:
        return messages
    cut = len(messages) - keep
    while cut > 1 and messages[cut].get("role") == "tool":
        cut -= 1
    if cut > 1 and messages[cut].get("role") == "assistant" and messages[cut - 1].get("role") == "user":
        cut -= 1
    return [messages[0]] + messages[cut:]


def _default_label(ev: Event) -> str:
    what = ev.op or ev.surface
    return f"{what} on {ev.artifact_id}"


_TAGS = re.compile(r"<(script|style)[^>]*>.*?</\1>|<[^>]+>", re.DOTALL | re.IGNORECASE)


class Agent:
    def __init__(
        self,
        workspace: Workspace | str | Path,
        model: Model,
        *,
        config: Config | None = None,
        tools: ToolRegistry | Callable | list | None = None,
        identity: str = "",
        channels: list[Channel] | None = None,
        chat: bool | Chat = True,
        policy: Policy | None = None,
        limits: Limits | None = None,
        usage_file: str | Path | None = None,
        agent_id: str = "agent",
        human_id: str = "user",
        on_event: Callable[[str, dict], None] | None = None,
        recall: Recall | None = None,
        skills: list[str | Path] | None = None,
        approval: dict[str, str] | None = None,
        mcp: list[MCP] | None = None,
    ) -> None:
        self.ws = workspace if isinstance(workspace, Workspace) else Workspace(workspace)
        self.model = model
        self.cfg = config or Config()
        self.on_event = on_event
        self._trace_file: Path | None = None
        # Events the gate let through, waiting for a wake. A file, so it survives restarts.
        self.inbox = Inbox(self.ws.root / "inbox.jsonl")
        # Things to do later; each comes into the inbox when due.
        self.schedules = Schedules(self.ws.root / "schedules.json")
        # Core memory (always shown) + saved facts and the workspace (searched on demand).
        self.memory = Memory(self.ws, recall, self.cfg.core_memory_chars)
        # Skills: the library you ship (read-only) plus the agent's own, in skills/.
        self.skills = Skills(self.ws.root / "skills", skills)
        self._env: dict | None = None  # the running wake's namespace (use_skill loads into it)
        self.agent_id, self.human_id = agent_id, human_id
        # per-wake state, read by channels
        self._actions: list[dict] = []
        self._live: set[str] | None = None  # channels the current wake's input arrived through
        self.busy = False  # True while a wake is running (for UIs: "thinking…")
        self._consumed: list[Event] = []  # inbox items this wake took
        self.error_streak = 0             # consecutive wakes that failed (model down, bad key…)
        # Spend limits, checked before every model call; usage persists in the workspace.
        self.usage = Usage(Path(usage_file) if usage_file else self.ws.root / "usage.json", limits)
        self._limit_noticed: str | None = None  # the day we last told the person
        self._gate_log: list[dict] = []  # gate decisions since the last wake, for its trace
        # Every tool the agent can call. A name used twice is an error naming both
        # sources (built-in, Agent(tools=...), a channel), never a silent override.
        self.registry = self._builtin_tools()
        self.registry.extend(ToolRegistry.of(tools, source="Agent(tools=...)"))
        # Held tool calls waiting for a person's OK (see plato/approval.py).
        self.approvals = Approvals(self.ws.root / "approvals.json")
        # Channels: every way in and out. Chat is one of them, installed by
        # default (pass chat=False for an agent that only works through others).
        self.channels: dict[str, Channel] = {}
        if chat:
            channels = [chat if isinstance(chat, Chat) else Chat(), *(channels or [])]
        for ch in channels or []:
            ch.bind(self)
            self.channels[ch.name] = ch
            ch_tools = ch.tools()
            if ch_tools is not None:
                self.registry.extend(ch_tools, source=f"channel {ch.name!r}")
        # approval={"send_email": "ask", "web_fetch": "deny"} sets or overrides @tool(approval=...).
        for name, mode in (approval or {}).items():
            self.registry.set_approval(name, mode)
        # The gate's rules: the base policy (empty by default), then each
        # channel's rules for its own events. First match wins.
        self.policy = (policy or Policy()).with_rules(
            *(r for ch in self.channels.values() for r in ch.gate_rules))
        # MCP servers: connected now, each one an object in the agent's namespace.
        self.mcp: dict[str, MCP] = {}
        for server in mcp or []:
            if server.name in self.registry or server.name in self.mcp:
                raise ValueError(f"MCP server name {server.name!r} is already taken by a tool or another server")
            server.start()
            server.resolve_approval()
            self.mcp[server.name] = server
        if self.mcp:
            self.registry.extend(self._mcp_tools(), source="MCP")
        self.system_prompt = build_system_prompt(identity)
        catalogue = self.registry.describe()
        if self.mcp:
            catalogue += ("\n\n  -- MCP servers --\n" + "\n".join(m.catalogue() for m in self.mcp.values())
                          + "\n  (* = needs approval. Call with keyword arguments; mcp_help(server, tool) first.)")
        self.tool_schema = build_tool_schema(catalogue)
        # circuit-breaker state (in memory; a restart is a natural reset)
        self._breaker_sig: tuple | None = None
        self._no_progress_wakes = 0
        self._breaker_tripped = False

    # ── public API ───────────────────────────────────────────────────────
    @property
    def chat(self) -> Chat:
        if "chat" not in self.channels:
            raise RuntimeError("this agent has no chat channel (built with chat=False)")
        return self.channels["chat"]

    @property
    def thread(self) -> str:
        return self.chat.thread

    def send(self, text: str) -> Event:
        """Shortcut for `agent.chat.send(text)`. Delivers it; `wake()` runs."""
        return self.chat.send(text)

    def deliver(self, event: Event) -> Decision:
        """Hand the agent an event. The gate decides on the spot whether it's
        worth a wake: if so it goes into the inbox, if not it is only observed.
        Channels call this from `receive()`; you rarely need it directly."""
        decision = should_respond(Participant(self.agent_id), event.as_gate_input(),
                                  ArtifactView(event.artifact_type), self.policy)
        return self._admit(event, decision)

    def _admit(self, event: Event, decision: Decision) -> Decision:
        """Record a gate decision and, if it's a yes, put the event in the inbox."""
        record = self._gate_record(event, decision)
        self._gate_log.append(record)
        if self.on_event:  # observers see every gate decision right away, woken or not
            with uncaptured():
                self.on_event("gate", record)
        if decision:
            event.reply_surface, event.reason = decision.surface, decision.reason
            self.inbox.add(event)
        return decision

    def schedule(self, when, note: str, every: str | int | None = None,
                 answer: str | None = None) -> Schedule:
        """Have `note` arrive in the agent's inbox at `when` (and then every
        `every`, if given). `when`: "in 2h", "09:00", "tomorrow 09:00",
        "2026-12-24 18:00" or a datetime. `answer` names the channel that
        answers it (default: chat, if the agent has one)."""
        if answer is not None and answer not in self.channels:
            raise ValueError(f"answer={answer!r}: this agent has no such channel "
                             f"(it has {sorted(self.channels) or 'none'})")
        return self.schedules.add(when, note, every, answer, by="code")

    def fire_due(self, now: datetime | None = None) -> list[Event]:
        """Move every schedule that is due into the inbox. `wake()` and
        `serve()` call this; call it yourself only if you drive the loop."""
        now = now or datetime.now().astimezone()
        events = []
        for sched, due in self.schedules.pop_due(now):
            late = now - due > timedelta(minutes=5)
            label = (f"Schedule {sched.id} (was due {due.astimezone():%a %H:%M}; missed while dormant)"
                     if late else f"Schedule {sched.id} is due")
            if sched.every:
                label += ", repeats"
            route = sched.answer or ("chat" if "chat" in self.channels else None)
            ev = Event(surface="schedule", artifact_id=f"schedule:{sched.id}", artifact_type="schedule",
                       actor_type="system", actor_id="clock", text=sched.note, op="due",
                       payload={"label": label, "schedule_id": sched.id, "every": sched.every})
            self._admit(ev, Decision(True, route, "scheduled"))
            events.append(ev)
        return events

    def close(self) -> None:
        """Disconnect MCP servers. (Everything else is files; nothing to close.)"""
        for server in self.mcp.values():
            server.close()

    def _mcp_tools(self) -> ToolRegistry:
        reg = ToolRegistry()

        @reg.tool(group="MCP servers")
        def mcp_help(server: str, tool: str | None = None) -> str:
            """Describe an MCP server's tools (or one tool): what each does and its arguments."""
            if server not in self.mcp:
                return f"[no MCP server {server!r}; servers: {', '.join(self.mcp)}]"
            tools = self.mcp[server].tools
            if tool is not None:
                return tools[tool].help() if tool in tools else f"[{server} has no tool {tool!r}; it has: {', '.join(tools)}]"
            return "\n\n".join(t.help() for t in tools.values()) or "(no tools)"
        return reg

    def _mcp_call(self, server: MCP, tool: str, kwargs: dict) -> str:
        if server.tools[tool].approval == "ask":
            return self._hold(f"{server.name}.{tool}", [], kwargs)
        return server.call(tool, kwargs)

    def decide(self, approval_id: str, approve: bool, by: str | None = None, note: str = "") -> Approval:
        """A person's decision on a held tool call. Approved: the call runs now
        and its result goes to the agent; rejected: the note does. Either way
        the agent wakes on it. Call from a UI button, a CLI command, a webhook."""
        a = self.approvals.settle(approval_id, approve, by or self.human_id, note)
        if approve:
            t = self.registry.get(a.tool)
            server, _, mcp_tool = a.tool.partition(".")
            if mcp_tool and server in self.mcp:
                a.result = self.mcp[server].call(mcp_tool, a.kwargs)[:6000]
            elif t is None:
                a.result = f"[not run: this agent no longer has a tool called {a.tool!r}]"
            else:
                try:
                    with uncaptured():
                        a.result = repr(t.fn(*a.args, **a.kwargs))[:4000]
                except Exception as e:  # the agent should hear about it, not the person's UI
                    a.result = f"[error] {type(e).__name__}: {e}"[:1000]
            self.approvals.update(a)
        verdict = "approved" if approve else "rejected"
        text = f"{a.call} was {verdict}"
        text += f": {a.result}" if approve else (f". Their note: {a.note}" if a.note else " (no note).")
        ev = Event(surface="approval", artifact_id=f"approval:{a.id}", artifact_type="approval",
                   actor_type="human", actor_id=a.decided_by, text=text, op=verdict,
                   payload={"label": f"Approval {a.id} {verdict} by {a.decided_by}", "approval": a.id})
        route = a.channel if a.channel in self.channels else ("chat" if "chat" in self.channels else None)
        self._admit(ev, Decision(True, route, "approval-decided"))
        self._emit("approval_decided", id=a.id, tool=a.tool, status=a.status)
        return a

    def _namespace(self) -> dict:
        """The tools as the agent's code sees them: tools that need approval
        are replaced by a stand-in that holds the call instead of running it."""
        ns = self.registry.namespace()
        for t in self.registry.tools():
            if t.approval == "ask":
                ns[t.name] = self._holder(t)
        for server in self.mcp.values():
            ns[server.name] = ServerHandle(server, lambda tool, kw, s=server: self._mcp_call(s, tool, kw))
        return ns

    def _holder(self, t) -> Callable:
        sig = inspect.signature(t.fn)

        @functools.wraps(t.fn)
        def held(*args, **kwargs):
            sig.bind(*args, **kwargs)  # wrong arguments fail now, not after approval
            return self._hold(t.name, list(args), dict(kwargs))
        return held

    def _hold(self, name: str, args: list, kwargs: dict) -> str:
        a = self.approvals.hold(name, args, kwargs)
        a.channel = self._ask(a)
        self.approvals.update(a)
        self._emit("approval_requested", id=a.id, tool=a.tool, call=a.call, channel=a.channel)
        if a.channel:  # asking someone counts as acting: the person heard from the agent
            self._emit("channel_reply", channel=a.channel, artifact=None,
                       text=f"Approval needed ({a.id}): {a.call}")
        where = f"the user was asked in {a.channel}" if a.channel else \
            "no channel could ask anyone; your app must decide it"
        return (f"[held for approval {a.id}] {render_call(name, a.args, a.kwargs)} has not run: {where}. "
                "Don't wait for it: carry on or stop. The decision, and the result if approved, "
                "will arrive in your inbox.")

    def _ask(self, a: Approval) -> str | None:
        """Ask through the channel this wake's input came in on, else any that can."""
        live = [c for c in self.channels.values() if self._live and c.name in self._live]
        for ch in live + [c for c in self.channels.values() if c not in live]:
            if ch.request_approval(a):
                return ch.name
        return None

    def pending_inbox(self) -> list[InboxItem]:
        """What this agent hasn't handled yet."""
        return [self._inbox_item(ev) for ev in self.inbox.pending()]

    def wake(self, force: bool = False) -> WakeResult | None:
        """Run one wake if there is anything in the inbox (or `force` and there
        are active todos). Returns None if the agent stays dormant."""
        self.fire_due()
        inbox = self.pending_inbox()
        if not inbox and not (force and self.ws.active_todos()):
            return None
        over = self.usage.exceeded()
        if over:  # leave the inbox untouched: it's handled once there's budget again
            self._limit_reached(over, started=False)
            return WakeResult("over_limit", 0, summary=over)
        return self._run(inbox)

    def serve(self, stop: threading.Event | None = None, poll: float = 2.0) -> None:
        """Run always-on: dormant until something arrives in the inbox, then
        wake. Messages that arrive *during* a wake are delivered into it at the
        next step, so a person can keep typing while the agent works. Run it in
        a thread and set `stop` to end it."""
        stop = stop or threading.Event()
        while not stop.is_set():
            seen = self.inbox.version  # before checking, so nothing slips between
            result = self.wake()
            if result is None:
                nxt = self.schedules.next_due()
                timeout = poll
                if nxt is not None:  # don't oversleep a schedule
                    left = (nxt - datetime.now().astimezone()).total_seconds()
                    timeout = max(0.0, min(poll, left))
                self.inbox.wait(seen, timeout=timeout)
            elif result.outcome == "error":
                # Back off instead of hammering a provider that is down: 5s, 10s, … 5 min.
                stop.wait(min(5 * 2 ** (self.error_streak - 1), 300))
            elif result.outcome == "over_limit":
                stop.wait(60)  # nothing to do until the limit resets (or is raised)

    # ── the loop ─────────────────────────────────────────────────────────
    def _run(self, inbox) -> WakeResult:
        self.busy = True
        self._consumed = []
        try:
            result = self._run_inner(inbox)
            self.error_streak = 0
            return result
        except Exception as e:  # a failed wake must not kill an always-on agent
            return self._failed(e)
        finally:
            self.busy = False
            self._live = None
            self._env = None
            self._trace_file = None  # events between wakes don't belong to the last wake's trace

    def _run_inner(self, inbox) -> WakeResult:
        cfg, ws = self.cfg, self.ws
        self._actions = []
        self._trace_file = ws.traces / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}.jsonl"

        sig = self._todo_signature()
        if sig != self._breaker_sig:
            self._breaker_sig, self._no_progress_wakes, self._breaker_tripped = sig, 0, False
        budget = min(cfg.breaker_paused_steps, cfg.max_steps) if self._breaker_tripped else cfg.max_steps

        shown = {i.id for i in inbox}
        standing = [c for c in (ch.context(shown) for ch in self.channels.values()) if c]
        waiting = self.approvals.render_pending()
        if waiting:
            standing.append("--- waiting for approval ---\n" + waiting)
        skills = self.skills.render()
        if skills:
            standing.append("--- skills ---\n" + skills)
        upcoming = self.schedules.render()
        if upcoming:
            standing.append("--- schedules (upcoming) ---\n" + upcoming)
        context = build_wake_context(ws, inbox, channels=self.channels, standing=standing,
                                     memory_note=self.memory.summary())
        # No input (continuing open todos) → nothing to answer, nothing held back.
        self._live = self._live_channels(inbox) if inbox else None
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": context}]
        if self._no_progress_wakes:
            messages.append({"role": "user", "content": render(
                "correction_circuit_breaker", WAKES=self._no_progress_wakes)})
        self._consumed += self.inbox.take({i.id for i in inbox})
        for record in self._gate_log:  # into this wake's trace (observers already saw them)
            self._trace("gate", record)
        self._gate_log = []
        self._emit("wake", context=context, budget=budget, inbox=len(inbox))

        executor = Executor(self._namespace(), cfg.output_cap)
        self._env = executor.env
        progress_start = ws.progress
        had_inbox = bool(inbox)
        wrap_at = min(cfg.wrap_up_steps, budget // 3)
        step = used = rejections = 0
        warned = False

        while used < budget:
            step += 1
            used += 1
            if step > 1:
                self.fire_due()
                arrived = self.pending_inbox()
                if arrived:
                    self._consumed += self.inbox.take({i.id for i in arrived})
                    if self._live is not None:  # newly addressed channels go live
                        self._live = self._live | self._live_channels(arrived)
                    items = render_inbox(arrived, self.channels)
                    messages.append({"role": "user", "content": render("mid_run_message", ITEMS=items)})
                    self._emit("mid_run_inbox", items=len(arrived))
                    used, warned, had_inbox = 1, False, True  # new input buys a fresh budget
            if not warned and wrap_at > 0 and budget - used < wrap_at:
                messages.append({"role": "user", "content": render("budget_wrap_up", STEPS_LEFT=budget - used + 1)})
                warned = True
                self._emit("guard", name="budget_wrap_up", steps_left=budget - used + 1)

            messages = trim_history(messages, cfg.history_max_messages)
            over = self.usage.exceeded()
            if over:  # checked before every model call, so a long run can't blow through it
                self._limit_reached(over, started=True)
                ws.log(f"(stopped mid-run: {over})")
                self._emit("end", outcome="over_limit")
                return self._result("over_limit", step, over)
            turn = self.model.complete(messages, self.tool_schema)
            self.usage.record(turn.usage)
            if turn.code is None:
                messages.append({"role": "assistant", "content": turn.text or "",
                                 **({"_native": turn.native} if turn.native else {})})
                messages.append({"role": "user", "content": render("nudge_no_tool_call")})
                self._emit("no_tool_call", text=turn.text)
                continue

            actions_before = len(self._actions)
            result = executor.run(turn.code)
            out = result.output or "(no output)"
            for a in self._actions[actions_before:]:
                out += f"\n[delivered via {a['channel']}]"
            assistant = {"role": "assistant", "content": turn.text or None, "tool_calls": [{
                "id": turn.call_id, "type": "function",
                "function": {"name": "run", "arguments": json.dumps({"thoughts": turn.thoughts, "code": turn.code})},
            }]}
            if turn.native:
                assistant["_native"] = turn.native  # private: adapters strip "_" keys they don't own
            messages.append(assistant)
            messages.append({"role": "tool", "tool_call_id": turn.call_id, "content": out})
            self._emit("step", step=step, thoughts=turn.thoughts, code=turn.code,
                       status=result.status, output=result.output, usage=turn.usage)

            if result.status != "stop":
                continue

            # ── stop requested: apply the guards ──
            answered = bool(self._actions)
            if step == 1 and had_inbox and not answered and not ws.non_terminal_todos():
                rejections += 1
                messages.append({"role": "user", "content": render("correction_planning_guard")})
                self._emit("guard", name="silent_stop")
                continue
            active = ws.active_todos()
            if active:
                rejections += 1
                if rejections > cfg.max_stop_rejections:
                    ws.log(f"(ended: stop guard exhausted with {len(active)} active todo(s)) {result.summary}")
                    self._emit("end", outcome="stop_guard_exhausted")
                    return self._result("stop_guard_exhausted", step, result.summary)
                lines = "\n".join(t.render() for t in active)
                messages.append({"role": "user", "content": render("correction_stop_guard", TODO_LINES=lines)})
                self._emit("guard", name="open_todo_stop", active=len(active), rejection=rejections)
                continue

            ws.log(result.summary or "(stopped without a summary)")
            ws.clear_resolved_todos()
            self._breaker_sig, self._no_progress_wakes, self._breaker_tripped = self._todo_signature(), 0, False
            self._emit("end", outcome="stopped", summary=result.summary)
            return self._result("stopped", step, result.summary)

        # ── budget ran out ──
        if ws.progress > progress_start:
            self._no_progress_wakes, self._breaker_tripped = 0, False
            self._breaker_sig = self._todo_signature()
            ws.log("(ran out of steps; work carried over to the next wake)")
            self._emit("end", outcome="budget_exhausted")
            return self._result("budget_exhausted", step)

        sig = self._todo_signature()
        if sig != self._breaker_sig:
            self._breaker_sig, self._no_progress_wakes = sig, 0
        self._no_progress_wakes += 1
        if self._no_progress_wakes >= cfg.breaker_max_wakes and not self._breaker_tripped:
            self._breaker_tripped = True
            stuck = ws.active_todos()
            for t in stuck:
                ws.set_todo_status(t.position, "blocked", "paused: no progress after repeated attempts")
            self._breaker_sig = self._todo_signature()
            self._notify(
                f"I've paused: I made no progress on {len(stuck)} item(s) after "
                f"{self._no_progress_wakes} attempts. Tell me what to change and I'll pick it back up."
            )
            ws.log(f"(circuit breaker tripped after {self._no_progress_wakes} no-progress wakes)")
            self._emit("guard", name="circuit_breaker_tripped", wakes=self._no_progress_wakes)
            self._emit("end", outcome="stuck")
            return self._result("stuck", step)
        ws.log("(ran out of steps with no progress)")
        self._emit("end", outcome="budget_exhausted", no_progress_wakes=self._no_progress_wakes)
        return self._result("budget_exhausted", step)

    def _limit_reached(self, reason: str, started: bool) -> None:
        self._emit("over_limit", reason=reason, mid_run=started)
        today = datetime.now().date().isoformat()
        if self._limit_noticed != today:  # once a day, not on every message
            self._limit_noticed = today
            self._notify(f"I've paused: {reason}. "
                         + ("I stopped partway; " if started else "")
                         + "new messages will wait until the limit resets or is raised.")

    def _failed(self, error: Exception) -> WakeResult:
        """A wake crashed (usually the model call: bad key, provider down).
        If the agent hadn't acted yet, its input goes back to the inbox to be
        retried; if it had, retrying would repeat what it already did, so the
        input stays handled. Either way the person hears about it once."""
        self.error_streak += 1
        detail = f"{type(error).__name__}: {error}"[:300]
        retry = not self._actions and bool(self._consumed)
        if retry:
            self.inbox.put_back(self._consumed)
        self._emit("error", error=detail, retrying=retry, streak=self.error_streak)
        self.ws.log(f"(wake failed: {detail})")
        if self.error_streak == 1:
            self._notify("I ran into a problem and couldn't finish: "
                         f"{detail}. " + ("I'll retry shortly." if retry else "Please check and ask me again."))
        return self._result("error", 0, detail)

    def _use_skill(self, name: str) -> str:
        skill = self.skills.get(name)
        path = skill.path / "skill.py"
        if not path.is_file():
            return f"[skill {name!r} has no code] read_skill({name!r}) for its instructions"
        if self._env is None:
            raise RuntimeError("use_skill() only works while the agent is running")
        module = dict(self._env)  # skill code can call the agent's tools
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module)
        loaded, refused = [], []
        for key, fn in module.items():
            if key.startswith("_") or not inspect.isfunction(fn) or fn.__code__.co_filename != str(path):
                continue
            if key in self.registry.namespace():
                refused.append(key)
                continue
            self._env[key] = fn
            doc = (inspect.getdoc(fn) or "").split("\n")[0]
            loaded.append(f"  {key}{inspect.signature(fn)}" + (f"  {doc}" if doc else ""))
        out = f"loaded from skill {name!r}:\n" + ("\n".join(loaded) or "  (no public functions)")
        if refused:
            out += f"\n[not loaded, would hide a tool of the same name: {', '.join(refused)}]"
        return out

    # ── helpers ──────────────────────────────────────────────────────────
    def _result(self, outcome: str, steps: int, summary: str = "") -> WakeResult:
        self._live = None
        return WakeResult(outcome, steps, list(self._actions), summary, self._trace_file)

    def _inbox_item(self, ev: Event) -> InboxItem:
        """Turn an event into what the model sees. The gate's route picks the
        channel that answers: one named by the rule, or the one owning the
        artifact type. The label comes from where the event came from, which
        can differ (a file appearing, answered in chat)."""
        route = ev.reply_surface
        channel = self.channels.get(route) or self._owner(route)
        origin = self._owner(ev.artifact_type)
        label = ((origin.label(ev) if origin else None) or ev.payload.get("label")
                 or (channel.label(ev) if channel else None) or _default_label(ev))
        meta = channel.meta(ev) if channel else {}
        ts = datetime.fromisoformat(ev.created_at).astimezone().strftime("%H:%M")
        return InboxItem(ev.event_id, ts, label, ev.text, channel.name if channel else None, meta)

    def _owner(self, artifact_type: str | None) -> Channel | None:
        return next((c for c in self.channels.values() if artifact_type in c.artifact_types), None)

    def _todo_signature(self) -> tuple:
        return tuple(t.title for t in self.ws.non_terminal_todos())

    def _live_channels(self, items: list[InboxItem]) -> set[str]:
        """Channels this input arrived through. An item no channel owns makes
        every channel live (there's no better place to answer it)."""
        if any(i.channel is None for i in items):
            return set(self.channels)
        return {i.channel for i in items}

    def _withheld(self, channel: Channel) -> bool:
        """Is `channel` held back on this wake? Only for channels that answer
        only when asked, and only while a wake is running on some input."""
        return channel.answer_only_when_asked and self._live is not None and channel.name not in self._live

    def _notify(self, text: str) -> None:
        """The harness telling the person something (not the model speaking)."""
        if not any(ch.notify(text) for ch in self.channels.values()):
            self._emit("notify_undelivered", text=text)

    def _gate_record(self, ev: Event, decision: Decision) -> dict:
        return {"event": ev.event_id, "surface": ev.surface, "op": ev.op, "artifact": ev.artifact_id,
                "actor": ev.actor_id, "participant": self.agent_id,
                "respond": decision.respond, "reason": decision.reason}

    def _trace(self, kind: str, data: dict) -> None:
        if self._trace_file is not None:
            rec = {"ts": datetime.now().isoformat(timespec="seconds"), "kind": kind, **data}
            with self._trace_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")

    def _emit(self, kind: str, **data) -> None:
        if kind == "channel_reply":
            self._actions.append({"channel": data["channel"], "artifact": data.get("artifact"),
                                  "text": data.get("text", "")})
        self._trace(kind, data)
        if self.on_event:
            with uncaptured():  # an observer's prints belong on screen, not in the agent's output
                self.on_event(kind, data)

    def _builtin_tools(self) -> ToolRegistry:
        reg, ws = ToolRegistry(source="built-in"), self.ws

        @reg.tool(group="Talk & lifecycle")
        def stop(summary: str = "") -> None:
            """Go dormant. Pass a one-sentence summary for your log."""
            raise StopRun(str(summary))

        @reg.tool(group="Todo list (your plan)")
        def add_todo(title: str) -> int:
            """Queue an active todo; returns its position number."""
            return ws.add_todo(title)

        @reg.tool(group="Todo list (your plan)")
        def mark_todo_done(position: int) -> str:
            """Mark a todo done."""
            return ws.set_todo_status(position, "done").render()

        @reg.tool(group="Todo list (your plan)")
        def mark_todo_blocked(position: int, reason: str = "") -> str:
            """Park a todo as waiting on the user."""
            return ws.set_todo_status(position, "blocked", reason).render()

        @reg.tool(group="Todo list (your plan)")
        def mark_todo_active(position: int) -> str:
            """Re-activate a blocked todo once the user has answered."""
            return ws.set_todo_status(position, "active").render()

        @reg.tool(group="Todo list (your plan)")
        def mark_todo_cancelled(position: int, reason: str = "") -> str:
            """Drop a todo as won't-do (only with the user's OK)."""
            return ws.set_todo_status(position, "cancelled", reason).render()

        @reg.tool(group="Todo list (your plan)")
        def list_todos() -> str:
            """Render the todo list."""
            return ws.render_todos()

        @reg.tool(group="Files (your files/ folder)")
        def read_file(path: str) -> str:
            """Read a file."""
            return ws.resolve(path).read_text(encoding="utf-8")

        @reg.tool(group="Files (your files/ folder)")
        def write_file(path: str, content: str) -> str:
            """Create or overwrite a file."""
            p = ws.resolve(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            ws.note_write()
            return f"wrote {path} ({len(content)} chars)"

        @reg.tool(group="Files (your files/ folder)")
        def edit_file(path: str, old: str, new: str) -> str:
            """Replace one exact occurrence of `old` with `new`."""
            p = ws.resolve(path)
            text = p.read_text(encoding="utf-8")
            n = text.count(old)
            if n != 1:
                return f"[edit refused] `old` occurs {n} times in {path}; it must occur exactly once"
            p.write_text(text.replace(old, new, 1), encoding="utf-8")
            ws.note_write()
            return f"edited {path}"

        @reg.tool(group="Files (your files/ folder)")
        def append_file(path: str, content: str) -> str:
            """Append to a file (creates it if missing)."""
            p = ws.resolve(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(content)
            ws.note_write()
            return f"appended to {path}"

        @reg.tool(group="Files (your files/ folder)")
        def list_files(path: str = ".") -> str:
            """List a folder."""
            p = ws.resolve(path)
            if not p.exists():
                return f"(no such folder: {path})"
            entries = sorted(p.iterdir())
            return "\n".join(e.name + ("/" if e.is_dir() else "") for e in entries) or "(empty folder)"

        @reg.tool(group="Schedules (later, or on repeat)")
        def schedule(when: str, note: str, every: str | None = None) -> str:
            """Have `note` come back to your inbox at `when`, and then every `every` if given.

            Args:
                when: "in 20m", "in 2h", "09:00" (the next one), "tomorrow 09:00" or "2026-12-24 18:00", local time.
                note: What to do then. It arrives with nothing else, so make it stand on its own.
                every: Repeat interval, e.g. "1h", "1d", "1w". Omit for once.
            """
            s = self.schedules.add(when, note, every, by="agent")
            return f"scheduled {s.render()}"

        @reg.tool(group="Schedules (later, or on repeat)")
        def list_schedules() -> str:
            """List your schedules, soonest first."""
            return "\n".join(s.render() for s in self.schedules.all()) or "(no schedules)"

        @reg.tool(group="Schedules (later, or on repeat)")
        def cancel_schedule(schedule_id: str) -> str:
            """Cancel a schedule by its id (e.g. "s-3f9a1c")."""
            if self.schedules.cancel(schedule_id):
                return f"cancelled {schedule_id}"
            return f"[no schedule {schedule_id!r}] list_schedules() shows the ids"

        @reg.tool(group="Memory")
        def remember(fact: str, core: bool = False) -> str:
            """Save a fact for later; find it again with recall().

            Args:
                fact: One self-contained fact, e.g. "Ada's sister Ines visits on 14 March".
                core: True for the few facts needed on every wake (who the user is, standing preferences). Core memory is shown each wake and has a size limit.
            """
            return self.memory.remember(fact, core)

        @reg.tool(group="Memory")
        def recall(query: str, limit: int = 8, source: str | None = None) -> str:
            """Search saved facts, core memory, your files, your full log and past conversations.

            Args:
                query: Keywords, e.g. "Ines visit March". Results are ranked by matching words.
                limit: How many results to return.
                source: Only search one place: "memory", "core memory", "files", "log", or a channel name like "chat".
            """
            return self.memory.render_search(query, limit, source,
                                             exclude={e.event_id for e in self._consumed})

        @reg.tool(group="Memory")
        def forget(ref: str) -> str:
            """Drop a saved fact by its id (m-…), or a core-memory line by part of its text."""
            return self.memory.forget(ref)

        @reg.tool(group="Skills")
        def read_skill(name: str, file: str | None = None) -> str:
            """Read a skill's instructions (or one of its files) before doing a task it covers."""
            skill = self.skills.get(name)
            if file:
                return skill.read(file)
            files = skill.files()
            listing = f"\n\n(files in this skill: {', '.join(files)}; read_skill({name!r}, file))" if files else ""
            return skill.instructions() + listing

        @reg.tool(group="Skills")
        def use_skill(name: str) -> str:
            """Load a skill's code (its skill.py) so its functions are ready to call."""
            return self._use_skill(name)

        @reg.tool(group="Skills")
        def write_skill(name: str, description: str, instructions: str, code: str | None = None) -> str:
            """Save know-how you'll need again as a skill.

            Args:
                name: Lowercase words joined by hyphens, e.g. "split-bill".
                description: One line: what it does and when to use it. This is all you'll see of it on later wakes.
                instructions: Markdown steps, written for someone who has never seen this task.
                code: Optional Python defining functions; use_skill(name) loads them later.
            """
            skill = self.skills.write(name, description, instructions, code)
            self.ws.note_write()
            return f"saved skill {skill.name!r}" + (" with code" if code else "")

        @reg.tool(group="Web")
        def web_fetch(url: str, max_chars: int = 8000) -> str:
            """Fetch a URL and return its text (HTML stripped)."""
            req = urllib.request.Request(url, headers={"User-Agent": "plato/0.1"})
            with urllib.request.urlopen(req, timeout=20) as r:
                raw = r.read(2_000_000).decode(r.headers.get_content_charset() or "utf-8", "replace")
            text = re.sub(r"\s+", " ", _TAGS.sub(" ", raw)).strip()
            return text[:max_chars]

        return reg
