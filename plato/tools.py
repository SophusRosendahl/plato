"""Tools: plain Python functions the agent can call from its code.

A tool is just a function. Giving it to an agent does two things: binds it into
the namespace the agent's code runs in, and adds an entry to the catalogue the
model sees, built from the function itself (its signature with type hints, the
first line of its docstring, and any `Args:` descriptions). There is no separate
schema to keep in sync with the code.

    @tool(group="Weather")
    def forecast(city: str, days: int = 1) -> str:
        \"\"\"Get the weather forecast for a city.

        Args:
            city: The city name, e.g. "Oslo".
            days: How many days ahead, 1 to 7.
        \"\"\"

    Agent(workspace, model, tools=[forecast])

`@tool` only marks a function (name, group, approval); nothing is registered
globally. Two tools with the same name are an error, never a silent override.

`@tool(approval="ask")` makes a tool need a person's OK: the agent's call is
held, the person is asked through a channel, and the call runs only once they
approve (see `plato/approval.py`). `Agent(approval={...})` sets or overrides
this per tool, including "deny" to switch a tool off.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

TOOL_MARK = "__plato_tool__"
APPROVAL_MODES = ("allow", "ask", "deny")


class ToolConflict(ValueError):
    """Two tools with the same name were given to one agent."""


def tool(fn: Callable | None = None, *, name: str | None = None, group: str | None = None,
         approval: str = "allow"):
    """Mark a function as a tool, optionally naming it, putting it in a group of
    the catalogue, and requiring approval ("ask"). Pass marked functions to
    `Agent(tools=[...])`."""
    _check_mode(approval)

    def mark(f: Callable) -> Callable:
        _check_callable(f)
        setattr(f, TOOL_MARK, {"name": name, "group": group, "approval": approval})
        return f
    return mark(fn) if fn is not None else mark


def _check_mode(mode: str) -> None:
    if mode not in APPROVAL_MODES:
        raise ValueError(f"approval must be one of {APPROVAL_MODES}, not {mode!r}")


def _check_callable(fn: Callable) -> None:
    if not callable(fn):
        raise TypeError(f"a tool must be a function, not {type(fn).__name__}")
    if inspect.iscoroutinefunction(fn):
        raise TypeError(f"{getattr(fn, '__name__', fn)!r} is async; tools must be plain functions "
                        "(wrap it: def f(...): return asyncio.run(async_f(...)))")


def _annotation(a) -> str:
    if a is inspect.Parameter.empty:
        return ""
    return a if isinstance(a, str) else inspect.formatannotation(a)


_ARGS_HEADER = re.compile(r"^\s*(Args|Arguments|Parameters):\s*$")
_ARG_LINE = re.compile(r"^\s{2,}(\*{0,2}\w+)(?:\s*\([^)]*\))?:\s*(.*)$")


def _arg_docs(doc: str) -> dict[str, str]:
    """Argument descriptions from a Google-style `Args:` section. An argument
    line is `name: text` at the section's first indent; deeper lines continue it."""
    lines = doc.splitlines()
    start = next((i for i, ln in enumerate(lines) if _ARGS_HEADER.match(ln)), None)
    if start is None:
        return {}
    out: dict[str, str] = {}
    arg_indent: int | None = None
    current: str | None = None
    for line in lines[start + 1:]:
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            break  # the next section
        m = _ARG_LINE.match(line)
        if m and (arg_indent is None or indent == arg_indent):
            arg_indent, current = indent, m.group(1).lstrip("*")
            out[current] = m.group(2).strip()
        elif current is not None:
            out[current] = (out[current] + " " + line.strip()).strip()
    return out


@dataclass
class Tool:
    name: str
    fn: Callable
    group: str
    source: str  # where it came from, for clash errors: "built-in", "channel 'chat'", …
    approval: str = "allow"  # "allow" | "ask"

    @property
    def doc(self) -> str:
        return inspect.getdoc(self.fn) or ""

    @property
    def summary(self) -> str:
        return self.doc.strip().splitlines()[0] if self.doc.strip() else ""

    @property
    def signature(self) -> str:
        try:
            sig = inspect.signature(self.fn)
        except (TypeError, ValueError):
            return f"{self.name}(...)"
        params = []
        for p in sig.parameters.values():
            text = p.name if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) else (
                ("*" if p.kind == p.VAR_POSITIONAL else "**") + p.name)
            hint = _annotation(p.annotation)
            if hint:
                text += f": {hint}"
            if p.default is not inspect.Parameter.empty:
                text += f" = {p.default!r}" if hint else f"={p.default!r}"
            params.append(text)
        ret = _annotation(sig.return_annotation)
        return f"{self.name}({', '.join(params)})" + (f" -> {ret}" if ret else "")

    @property
    def args(self) -> dict[str, str]:
        return _arg_docs(self.doc)


class ToolRegistry:
    def __init__(self, source: str = "tools") -> None:
        self.source = source
        self._tools: dict[str, Tool] = {}

    def add(self, fn: Callable, *, name: str | None = None, group: str | None = None,
            source: str | None = None, approval: str | None = None) -> Callable:
        _check_callable(fn)
        mark = getattr(fn, TOOL_MARK, {})
        mode = approval or mark.get("approval") or "allow"
        _check_mode(mode)
        self._insert(Tool(name or mark.get("name") or fn.__name__, fn,
                          group or mark.get("group") or "Tools", source or self.source, mode))
        return fn

    def tool(self, fn: Callable | None = None, *, name: str | None = None, group: str | None = None,
             approval: str | None = None):
        """Decorator form: `@registry.tool` or `@registry.tool(group="Web", approval="ask")`."""
        if fn is not None:
            return self.add(fn, name=name, group=group, approval=approval)
        return lambda f: self.add(f, name=name, group=group, approval=approval)

    def _insert(self, t: Tool) -> None:
        existing = self._tools.get(t.name)
        if existing is not None and existing.fn is not t.fn:
            raise ToolConflict(
                f"two tools are called {t.name!r}: one from {existing.source}, one from {t.source}. "
                f"Rename one, e.g. @tool(name=\"{t.name}_2\") or registry.add(fn, name=...).")
        self._tools[t.name] = t

    def extend(self, other: ToolRegistry, source: str | None = None) -> None:
        """Add another registry's tools; a name already taken is a ToolConflict."""
        for t in other._tools.values():
            self._insert(Tool(t.name, t.fn, t.group, source or t.source, t.approval))

    @classmethod
    def of(cls, tools: ToolRegistry | Callable | Iterable | None, source: str = "tools") -> ToolRegistry:
        """Build a registry from a registry, a function, or a list of either."""
        reg = cls(source)
        if tools is None:
            return reg
        if isinstance(tools, ToolRegistry):
            reg.extend(tools, source=source)
            return reg
        for item in ([tools] if callable(tools) else tools):
            if isinstance(item, ToolRegistry):
                reg.extend(item, source=source)
            else:
                reg.add(item)
        return reg

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def set_approval(self, name: str, mode: str) -> None:
        """"allow", "ask", or "deny" (removes the tool)."""
        _check_mode(mode)
        if name not in self._tools:
            raise KeyError(f"no tool called {name!r} to set approval on (tools: {', '.join(self._tools)})")
        if mode == "deny":
            del self._tools[name]
        else:
            self._tools[name].approval = mode

    def tools(self) -> list[Tool]:
        return list(self._tools.values())

    def namespace(self) -> dict[str, Callable]:
        return {name: t.fn for name, t in self._tools.items()}

    def describe(self) -> str:
        groups: dict[str, list[Tool]] = {}
        for t in self._tools.values():
            groups.setdefault(t.group, []).append(t)
        lines: list[str] = []
        for group, tools in groups.items():
            lines.append(f"  -- {group} --")
            for t in tools:
                held = "  [needs approval]" if t.approval == "ask" else ""
                lines.append(f"  {t.signature}  {t.summary}".rstrip() + held)
                for arg, text in t.args.items():
                    lines.append(f"      {arg}: {text}")
            lines.append("")
        return "\n".join(lines).rstrip()
