"""A small MCP server for examples/mcp.py: notes kept in a JSON file.

    python examples/notes_server.py notes.json     (speaks MCP over stdio)

Any MCP server works the same way; this one is here so the example runs
without accounts or network access.
"""

import json
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations

STORE = Path(sys.argv[1] if len(sys.argv) > 1 else "notes.json")
app = MCPServer("notes")


def load() -> list[str]:
    return json.loads(STORE.read_text()) if STORE.exists() else []


@app.tool(annotations=ToolAnnotations(read_only_hint=True))
def list_notes() -> list[str]:
    """List every note."""
    return load()


@app.tool()
def add_note(text: str) -> str:
    """Add a note."""
    notes = load() + [text]
    STORE.parent.mkdir(parents=True, exist_ok=True)
    STORE.write_text(json.dumps(notes))
    return f"added note {len(notes)}"


if __name__ == "__main__":
    app.run()
