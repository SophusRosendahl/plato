"""Skills: know-how the agent loads when a task calls for it.

A skill is a folder with a `SKILL.md`: YAML front matter with a `name` and a
one-line `description`, then instructions in Markdown. It is the same format
Claude's and other agents' skills use (agentskills.io), so existing skills work.
A skill can carry other files (templates, reference notes, scripts), which the
agent reads when the instructions point to them.

The agent sees every skill's name and description on each wake and reads the
full instructions only when a task matches, so a large library costs little.

Code-first addition: a skill may include `skill.py`. `use_skill(name)` runs it
and puts its public functions straight into the agent's namespace, so a skill
can hand over working code, not just instructions about code.

Two places skills come from:

- **A library you ship**: `Agent(skills=["./skills"])`, a folder of skill
  folders (or one skill folder). Read-only to the agent.
- **The agent's own**: `skills/` in its workspace. It writes one with
  `write_skill(...)` after working out something it will need again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
MAX_NAME = 64
MAX_DESCRIPTION = 1024


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Split a SKILL.md into its front matter (simple `key: value` YAML, with
    quoted values and `>`/`|` blocks) and its body."""
    if not text.startswith("---"):
        return {}, text
    end = re.search(r"^---\s*$", text[3:], re.M)
    if end is None:
        return {}, text
    head, body = text[3:3 + end.start()], text[3 + end.end():]
    meta: dict[str, str] = {}
    lines = head.strip("\n").splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", lines[i])
        i += 1
        if not m:
            continue
        key, value = m.group(1), m.group(2).strip()
        if value in (">", "|", ">-", "|-"):
            block = []
            while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                block.append(lines[i].strip())
                i += 1
            value = (" " if value.startswith(">") else "\n").join(block).strip()
        elif len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        elif len(value) >= 2 and value[0] == value[-1] == "'":
            value = value[1:-1].replace("''", "'")
        meta[key] = value
    return meta, body.lstrip("\n")


@dataclass
class Skill:
    name: str
    description: str
    path: Path               # the skill's folder
    source: str              # "library" or "workspace"

    @property
    def doc(self) -> Path:
        return self.path / "SKILL.md"

    def instructions(self) -> str:
        return parse_front_matter(self.doc.read_text(encoding="utf-8"))[1].strip()

    def files(self) -> list[str]:
        return sorted(p.relative_to(self.path).as_posix() for p in self.path.rglob("*")
                      if p.is_file() and p.name != "SKILL.md" and "__pycache__" not in p.parts)

    def read(self, file: str) -> str:
        p = (self.path / file).resolve()
        if self.path.resolve() not in p.parents or not p.is_file():
            raise FileNotFoundError(f"skill {self.name!r} has no file {file!r}; it has: {self.files() or 'none'}")
        return p.read_text(encoding="utf-8")


def load_skill(folder: Path, source: str) -> Skill | None:
    doc = folder / "SKILL.md"
    if not doc.is_file():
        return None
    meta, _ = parse_front_matter(doc.read_text(encoding="utf-8"))
    name = meta.get("name") or folder.name
    description = " ".join(meta.get("description", "").split()) or "(no description)"
    return Skill(name, description, folder, source)


class SkillConflict(ValueError):
    pass


class Skills:
    def __init__(self, workspace_dir: Path, library: list[str | Path] | None = None) -> None:
        self.dir = Path(workspace_dir)
        self.library: list[Skill] = []
        for root in library or []:
            root = Path(root)
            if not root.is_dir():
                raise FileNotFoundError(f"skills folder {str(root)!r} does not exist")
            folders = [root] if (root / "SKILL.md").is_file() else sorted(p for p in root.iterdir() if p.is_dir())
            for folder in folders:
                skill = load_skill(folder, "library")
                if skill is None:
                    continue
                clash = self._find(self.library, skill.name)
                if clash:
                    raise SkillConflict(f"two skills are called {skill.name!r}: {clash.path} and {skill.path}")
                self.library.append(skill)

    @staticmethod
    def _find(skills: list[Skill], name: str) -> Skill | None:
        return next((s for s in skills if s.name == name), None)

    def own(self) -> list[Skill]:
        if not self.dir.is_dir():
            return []
        found = (load_skill(p, "workspace") for p in sorted(self.dir.iterdir()) if p.is_dir())
        # A library skill wins a name clash; write_skill() refuses such names anyway.
        return [s for s in found if s and not self._find(self.library, s.name)]

    def all(self) -> list[Skill]:
        return self.library + self.own()

    def get(self, name: str) -> Skill:
        skill = self._find(self.all(), name)
        if skill is None:
            names = ", ".join(s.name for s in self.all()) or "none"
            raise KeyError(f"no skill called {name!r} (skills: {names})")
        return skill

    def write(self, name: str, description: str, instructions: str, code: str | None = None) -> Skill:
        name = str(name).strip()
        if not NAME_RE.match(name) or len(name) > MAX_NAME:
            raise ValueError(f"skill name {name!r}: use lowercase words joined by hyphens, e.g. 'split-bill'")
        description = " ".join(str(description).split())
        if not description or len(description) > MAX_DESCRIPTION:
            raise ValueError("a skill needs a one-line description (what it does and when to use it)")
        if self._find(self.library, name):
            raise SkillConflict(f"{name!r} is a library skill and can't be overwritten; pick another name")
        folder = self.dir / name
        folder.mkdir(parents=True, exist_ok=True)
        quoted = description.replace("\\", "\\\\").replace('"', '\\"')
        (folder / "SKILL.md").write_text(
            f'---\nname: {name}\ndescription: "{quoted}"\n---\n\n{str(instructions).strip()}\n', encoding="utf-8")
        if code is not None:
            compile(code, f"{name}/skill.py", "exec")  # refuse code that doesn't parse
            (folder / "skill.py").write_text(code.rstrip() + "\n", encoding="utf-8")
        return load_skill(folder, "workspace")

    def render(self) -> str:
        lines = []
        for s in self.all():
            extra = " [has code: use_skill()]" if (s.path / "skill.py").is_file() else ""
            lines.append(f"- {s.name}: {s.description}{extra}")
        return "\n".join(lines)
