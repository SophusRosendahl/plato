"""HTTP API: the agent as a service, driven from another program.

    python examples/api.py "What should I pack for Oslo?"

This starts an agent behind plato's HTTP API (on a free local port, with a
token), then plays the other program: it sends a chat message with the Python
client and follows the agent's work live over the event stream. In a real
setup the two sides are separate processes:

    plato serve myapp:agent --port 8765          # myapp.py builds the agent
    PlatoClient("http://127.0.0.1:8765", token=...).chat("...")

Any language can be the other side: it's plain JSON over HTTP, plus
server-sent events for the stream (see plato/server.py for every route).
"""

import os
import secrets
import sys
import threading
from pathlib import Path

from plato import Agent, ScriptedModel, connect
from plato.client import PlatoClient
from plato.server import serve_http

WORKSPACE = Path(__file__).parent / "workspace" / "api"


def model():
    if os.environ.get("PLATO_MODEL"):
        return connect(os.environ["PLATO_MODEL"])
    print("(no PLATO_MODEL: a scripted stand-in plays the model)")
    return ScriptedModel(['reply("Layers, a waterproof jacket and good boots: Oslo in winter is cold and wet.")\n'
                          'stop("Answered a packing question.")'])


def main(argv: list[str]) -> None:
    question = " ".join(argv) or "What should I pack for Oslo?"
    token = secrets.token_urlsafe(16)
    server = serve_http(Agent(WORKSPACE, model()), port=0, token=token)   # the service side
    print(f"agent served at {server.url}")

    client = PlatoClient(server.url, token=token)                          # the other program
    events = []
    listening, done = threading.Event(), threading.Event()

    def follow():
        stream = client.stream(timeout=120)
        listening.set()
        for ev in stream:
            events.append(ev)
            if ev["kind"] == "wake":
                print(f"[stream] agent woke ({ev['inbox']} item)")
            elif ev["kind"] == "step":
                print(f"[stream] step {ev['step']}: {ev['thoughts'] or '(code)'}")
            elif ev["kind"] == "channel_reply":
                print(f"agent › {ev['text']}")
            elif ev["kind"] == "end":
                print(f"[stream] dormant ({ev['outcome']})")
                done.set()
                return

    threading.Thread(target=follow, daemon=True).start()
    listening.wait(5)
    print(f"you   › {question}")
    sent = client.chat(question)
    print(f"[api] delivered {sent['event']['event_id']}: woke the agent = {sent['woke']} ({sent['reason']})")
    done.wait(120)
    print(f"[api] chat history now has {len(client.history())} messages")
    server.stop()


if __name__ == "__main__":
    main(sys.argv[1:])
