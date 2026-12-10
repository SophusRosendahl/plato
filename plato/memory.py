"""Memory: a small core the agent always sees, and everything else on demand.

**Core memory** is `memory.md`, shown on every wake. It is for the few things
the agent needs every time: who the user is, standing preferences. It has a
size limit, so it can't slowly crowd out the rest of the context; when it is
full, `remember(..., core=True)` is refused and the agent decides what to drop.

**Everything else is searched, not shown.** `remember(fact)` keeps a fact in
`memory/facts.jsonl`, and `recall(query)` searches those facts together with
core memory, the agent's files, its full daily log and every channel's history
(past conversations, comment threads…). Nothing has to be indexed ahead of
time: the workspace is read when the agent asks.

Search is keyword ranking (BM25) with no dependencies. To rank another way,
embeddings for instance, subclass `Recall` and override `rank()`, then pass it
as `Agent(recall=...)`.
"""

from __future__ import annotations

import json
import math
import re
import threading
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime

from plato.workspace import Workspace

TEXT_SUFFIXES = frozenset({".md", ".txt", ".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml",
                           ".html", ".htm", ".xml", ".py", ".js", ".ts", ".rst", ".log", ".ini",
                           ".toml", ".sql", ".eml", ""})
MAX_FILE_BYTES = 512_000
CHUNK_CHARS = 800
SNIPPET_CHARS = 320
# On an equal score, prefer what the agent deliberately kept over raw history.
SOURCE_RANK = {"memory": 3, "core memory": 3, "files": 2, "log": 1}
STOPWORDS = frozenset("""a an and are as at be but by can did do does for from had has have he her
him his how i if in into is it its me my no not of on or our she so than that the their them
then there these they this to too us was we were what when where which who why will with you
your yours""".split())


def tokens(text: str) -> list[str]:
    """Lowercase words, without stopwords, with a light plural fold."""
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOPWORDS:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


@dataclass
class Fact:
    id: str
    text: str
    at: str


@dataclass
class Chunk:
    """One searchable piece of the workspace."""
    source: str      # "memory", "core memory", "log", "files", or a channel name
    ref: str         # where exactly: a fact id, "notes.md:12", an event id
    text: str
    at: str = ""     # when, if known (ISO)

    def label(self) -> str:
        when = f" · {self.at[:16].replace('T', ' ')}" if self.at else ""
        if self.source == "files":
            return f"[files/{self.ref}{when}]"
        return f"[{self.source} {self.ref}{when}]" if self.ref else f"[{self.source}{when}]"


class Recall:
    """Ranks chunks against a query. Override `rank()` to search another way."""

    k1, b = 1.2, 0.75

    def rank(self, query: str, chunks: list[Chunk], limit: int) -> list[Chunk]:
        q = set(tokens(query))
        if not q or not chunks:
            return []
        docs = [Counter(tokens(c.text)) for c in chunks]
        n = len(docs)
        avg = sum(sum(d.values()) for d in docs) / n or 1.0
        df = Counter(t for d in docs for t in q if t in d)
        scored = []
        for i, d in enumerate(docs):
            length = sum(d.values()) or 1
            score = 0.0
            for t in q:
                f = d.get(t, 0)
                if f:
                    idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                    score += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / avg))
            if score > 0:
                scored.append((round(score, 6), SOURCE_RANK.get(chunks[i].source, 0), chunks[i].at, i))
        scored.sort(reverse=True)  # best first; ties go to saved facts, then the more recent
        return [chunks[i] for *_, i in scored[:limit]]


def _snippet(text: str, query: str) -> str:
    text = " ".join(text.split())
    if len(text) <= SNIPPET_CHARS:
        return text
    q = set(tokens(query))
    hit = next((m.start() for m in re.finditer(r"[A-Za-z0-9]+", text) if set(tokens(m.group())) & q), 0)
    start = max(0, hit - SNIPPET_CHARS // 3)
    piece = text[start:start + SNIPPET_CHARS]
    return ("…" if start else "") + piece + ("…" if start + SNIPPET_CHARS < len(text) else "")


def _paragraphs(text: str) -> list[tuple[int, str]]:
    """Split into chunks of whole paragraphs, about CHUNK_CHARS each,
    with the line number each starts on."""
    out, buf, start, line = [], [], 1, 1
    for para in re.split(r"(\n\s*\n)", text):
        if para.strip() == "":
            line += para.count("\n")
            continue
        if buf and sum(len(p) for p in buf) + len(para) > CHUNK_CHARS:
            out.append((start, "\n\n".join(buf)))
            buf = []
        if not buf:
            start = line
        buf.append(para)
        line += para.count("\n")
    if buf:
        out.append((start, "\n\n".join(buf)))
    return out


class Memory:
    def __init__(self, ws: Workspace, recall: Recall | None = None, core_limit: int = 4000) -> None:
        self.ws = ws
        self.recall = recall or Recall()
        self.core_limit = core_limit
        self.facts_path = ws.root / "memory" / "facts.jsonl"
        self.facts_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    # ── storing ──────────────────────────────────────────────────────────
    def core(self) -> str:
        return self.ws.memory()

    def facts(self) -> list[Fact]:
        if not self.facts_path.exists():
            return []
        lines = self.facts_path.read_text(encoding="utf-8").splitlines()
        return [Fact(**json.loads(ln)) for ln in lines if ln.strip()]

    def remember(self, fact: str, core: bool = False) -> str:
        text = " ".join(str(fact).split())
        if not text:
            return "[nothing to remember: the fact is empty]"
        with self._lock:
            if core:
                size = len(self.core()) + len(text) + 3
                if size > self.core_limit:
                    return (f"[core memory is full ({len(self.core())} of {self.core_limit} chars)] "
                            "forget() a core line that matters less, or remember this without core=True "
                            "and find it later with recall()")
                self.ws.remember(text)
                return "remembered (core: shown on every wake)"
            if any(f.text == text for f in self.facts()):
                return "already remembered"
            f = Fact("m-" + uuid.uuid4().hex[:6], text, datetime.now().astimezone().isoformat(timespec="seconds"))
            with self.facts_path.open("a", encoding="utf-8") as out:
                out.write(json.dumps(asdict(f)) + "\n")
            return f"remembered as {f.id} (find it with recall())"

    def forget(self, ref: str) -> str:
        """Drop a saved fact by id, or a core-memory line by (a unique part of) its text."""
        ref = str(ref).strip()
        with self._lock:
            facts = self.facts()
            keep = [f for f in facts if f.id != ref]
            if len(keep) < len(facts):
                self.facts_path.write_text("".join(json.dumps(asdict(f)) + "\n" for f in keep), encoding="utf-8")
                return f"forgot {ref}"
            lines = self.core().splitlines()
            hits = [ln for ln in lines if ref and ref.lower() in ln.lower()]
            if len(hits) == 1:
                lines.remove(hits[0])
                self.ws.memory_path.write_text("".join(ln + "\n" for ln in lines), encoding="utf-8")
                return f"forgot from core memory: {hits[0]}"
            if len(hits) > 1:
                return f"[{len(hits)} core lines match {ref!r}; quote more of the one to forget]"
            return f"[nothing matches {ref!r}: pass a fact id (m-…) or part of a core-memory line]"

    # ── searching ────────────────────────────────────────────────────────
    def chunks(self) -> list[Chunk]:
        out = [Chunk("memory", f.id, f.text, f.at) for f in self.facts()]
        out += [Chunk("core memory", "", ln.lstrip("- ")) for ln in self.core().splitlines() if ln.strip()]
        out += [self._log_chunk(ln) for ln in self.ws.log_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()]
        out += self._file_chunks()
        out += self._history_chunks()
        return out

    def _log_chunk(self, line: str) -> Chunk:
        m = re.match(r"- \[(\d{4}-\d\d-\d\d \d\d:\d\d)\] (.*)", line)
        return Chunk("log", "", m.group(2), m.group(1)) if m else Chunk("log", "", line)

    def _file_chunks(self) -> list[Chunk]:
        out = []
        for p in sorted(self.ws.files.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in TEXT_SUFFIXES or p.stat().st_size > MAX_FILE_BYTES:
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            rel = p.relative_to(self.ws.files).as_posix()
            at = datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds")
            out += [Chunk("files", f"{rel}:{line}", body, at) for line, body in _paragraphs(text)]
        return out

    def _history_chunks(self) -> list[Chunk]:
        out = []
        folder = self.ws.root / "channels"
        if not folder.is_dir():
            return out
        for path in sorted(folder.glob("*.jsonl")):
            for ln in path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                ev = json.loads(ln)
                if not ev.get("text") or ev.get("surface") == "reaction":
                    continue
                who = "you" if ev.get("actor_type") == "agent" else ev.get("actor_id") or "user"
                out.append(Chunk(path.stem, ev.get("event_id", ""), f"{who}: {ev['text']}",
                                 ev.get("created_at", "")))
        return out

    def search(self, query: str, limit: int = 8, source: str | None = None,
               exclude: set[str] | frozenset = frozenset()) -> list[Chunk]:
        """`exclude`: event ids to leave out (the ones the agent is looking at now)."""
        chunks = [c for c in self.chunks() if c.ref not in exclude]
        if source:
            chunks = [c for c in chunks if c.source == source]
        return self.recall.rank(query, chunks, limit)

    def render_search(self, query: str, limit: int = 8, source: str | None = None,
                      exclude: set[str] | frozenset = frozenset()) -> str:
        hits = self.search(query, limit, source, exclude)
        if not hits:
            where = f" in {source}" if source else ""
            return f"(nothing found{where} for {query!r}; try other words)"
        return "\n".join(f"{c.label()} {_snippet(c.text, query)}" for c in hits)

    def summary(self) -> str:
        """The line under core memory on every wake."""
        n = len(self.facts())
        if not n:
            return ""
        return (f"({n} more saved fact{'s' if n != 1 else ''}; recall(query) searches them, "
                "your files, log and past conversations)")
