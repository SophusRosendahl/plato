"""CLI.

    plato chat  --workspace ./ws          talk to an always-on agent (type while it works;
                                          /approve ID or /reject ID [why] for held tool calls)
    plato watch --workspace ./ws DIR      wake the agent when files land in DIR
    plato serve myapp:agent [--port 8765] run your agent as an HTTP API (see plato/server.py);
                                          myapp.py defines `agent` (an Agent, or a function
                                          returning one). PLATO_TOKEN sets the bearer token.

Model: PLATO_MODEL="provider:model", e.g. anthropic:claude-opus-5-5,
openai:gpt-5, ollama:llama3.3 (see plato.connect for every provider).
Spend limit: PLATO_DAILY_TOKENS caps input + output tokens per day.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import threading
import time
from pathlib import Path

from plato.agent import Agent, Config
from plato.channels import Channel
from plato.chat import Chat
from plato.connect import connect, providers
from plato.server import serve_http
from plato.should_respond import Rule
from plato.usage import Limits

try:
    import readline  # keeps your half-typed line intact when the agent prints
except ImportError:  # e.g. Windows
    readline = None

DIM, BOLD, CYAN, YELLOW, RESET = "\033[2m", "\033[1m", "\033[36m", "\033[33m", "\033[0m"
PROMPT = f"{BOLD}you ›{RESET} "


def _say(line: str) -> None:
    """Print above the prompt without eating what the user is typing."""
    typed = readline.get_line_buffer() if readline else ""
    print(f"\r\033[K{line}\n{PROMPT}{typed}", end="", flush=True)


def _printer(verbose: bool):
    def on_event(kind: str, data: dict) -> None:
        if kind == "wake":
            _say(f"{DIM}── wake (budget {data['budget']} steps, {data['inbox']} inbox item(s)) ──{RESET}")
        elif kind == "step" and verbose:
            _say(f"{DIM}[step {data['step']}] {data.get('thoughts', '')}{RESET}")
            for ln in (data.get("code") or "").splitlines():
                _say(f"{DIM}  │ {ln}{RESET}")
            if data.get("output"):
                for ln in data["output"].rstrip().splitlines()[:15]:
                    _say(f"{DIM}  ↳ {ln}{RESET}")
        elif kind == "guard":
            extra = {k: v for k, v in data.items() if k != "name"}
            _say(f"{YELLOW}⛨ guard: {data['name']} {extra or ''}{RESET}")
        elif kind == "end":
            _say(f"{DIM}── dormant ({data['outcome']}) ──{RESET}")
    return on_event


def _build_agent(args, extra_channels: list | None = None) -> Agent:
    spec = os.environ.get("PLATO_MODEL")
    if not spec:
        sys.exit("set PLATO_MODEL, e.g. anthropic:claude-opus-5-5, openai:gpt-5 or ollama:llama3.3 "
                 f"(providers: {', '.join(providers())})")
    try:
        model = connect(spec)
    except ValueError as e:
        sys.exit(str(e))
    return Agent(
        args.workspace, model,
        config=Config(max_steps=args.max_steps),
        limits=Limits(daily_tokens=int(os.environ["PLATO_DAILY_TOKENS"])) if os.environ.get("PLATO_DAILY_TOKENS") else None,
        chat=Chat(on_message=lambda text: _say(f"{BOLD}{CYAN}agent ›{RESET} {text}")),
        channels=extra_channels,
        on_event=_printer(args.verbose),
    )


def chat(args) -> None:
    agent = _build_agent(args)
    stop = threading.Event()
    threading.Thread(target=agent.serve, kwargs={"stop": stop}, daemon=True).start()
    print(f"{DIM}workspace: {agent.ws.root}  (type any time, even while it works; ctrl-d to quit){RESET}")
    try:
        while True:
            text = input(PROMPT).strip()
            if text.startswith(("/approve", "/reject")):
                _decide(agent, text)
            elif text:
                agent.send(text)  # into the inbox; serve() picks it up
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        stop.set()


def _decide(agent: Agent, command: str) -> None:
    """/approve a-1f2e3d  ·  /reject a-1f2e3d not that address"""
    verb, _, rest = command.partition(" ")
    approval_id, _, note = rest.strip().partition(" ")
    if not approval_id:
        pending = agent.approvals.render_pending()
        print(pending or "(nothing is waiting for approval)")
        return
    try:
        agent.decide(approval_id, verb == "/approve", note=note)
    except (KeyError, ValueError) as e:
        print(f"{YELLOW}{e}{RESET}")


class FolderWatch(Channel):
    """A file appearing in a watched folder wakes the agent; it answers in chat."""

    name = "folder"
    artifact_types = ("file",)
    gate_rules = (Rule("status", True, op="upload", answer="chat", reason="file-appeared"),)

    def label(self, event) -> str:
        return f"New file {event.payload.get('name')} in the watched folder"


def watch(args) -> None:
    folder_watch = FolderWatch()
    agent = _build_agent(args, extra_channels=[folder_watch])
    stop = threading.Event()
    threading.Thread(target=agent.serve, kwargs={"stop": stop}, daemon=True).start()
    folder = Path(args.folder).resolve()
    seen = {p.name for p in folder.iterdir()} if folder.exists() else set()
    print(f"{DIM}watching {folder} — drop a file in to wake the agent (ctrl-c to quit){RESET}")
    try:
        while True:
            current = {p.name: p for p in folder.iterdir() if p.is_file()} if folder.exists() else {}
            for name in sorted(set(current) - seen):
                body = current[name].read_text(encoding="utf-8", errors="replace")[:4000]
                folder_watch.receive(f"file:{folder / name}", "file", "status", body, op="upload", name=name)
                seen.add(name)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print()
    finally:
        stop.set()


def load_agent(spec: str) -> Agent:
    """'myapp:agent' -> the Agent in myapp.py (run from its folder); a function is called."""
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        sys.exit(f"expected module:attribute, e.g. myapp:agent (got {spec!r})")
    sys.path.insert(0, os.getcwd())
    try:
        obj = getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as e:
        sys.exit(f"can't load {spec}: {e}")
    agent = obj() if callable(obj) and not isinstance(obj, Agent) else obj
    if not isinstance(agent, Agent):
        sys.exit(f"{spec} is a {type(agent).__name__}, not a plato Agent")
    return agent


def serve(args) -> None:
    agent = load_agent(args.app)
    token = os.environ.get("PLATO_TOKEN")
    try:
        server = serve_http(agent, args.host, args.port, token)
    except (ValueError, OSError) as e:
        sys.exit(str(e))
    print(f"serving agent {agent.agent_id!r} at {server.url}  "
          f"({'token required' if token else 'no token: localhost only'}; ctrl-c to stop)", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print()
    finally:
        server.stop()
        agent.close()


def main() -> None:
    p = argparse.ArgumentParser(prog="plato")
    p.add_argument("--workspace", default="./workspace")
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("-v", "--verbose", action="store_true", help="show thoughts, code and output per step")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("chat")
    w = sub.add_parser("watch")
    w.add_argument("folder")
    w.add_argument("--interval", type=float, default=2.0)
    s = sub.add_parser("serve")
    s.add_argument("app", help="module:attribute, e.g. myapp:agent")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    {"chat": chat, "watch": watch, "serve": serve}[args.cmd](args)


if __name__ == "__main__":
    main()
