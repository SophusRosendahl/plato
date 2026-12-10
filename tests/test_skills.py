"""Skills: SKILL.md parsing, library + workspace skills, read/use/write tools."""

import pytest

from plato import Agent, ScriptedModel
from plato.skills import SkillConflict, Skills, parse_front_matter


def make_skill(root, name, description, body="Do the thing.", code=None, folder=None):
    d = root / (folder or name)
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n")
    if code:
        (d / "skill.py").write_text(code)
    return d


def test_front_matter_forms():
    meta, body = parse_front_matter('---\nname: pdf\ndescription: "Fill: PDF forms"\nlicense: MIT\n---\n# Hi\n')
    assert meta == {"name": "pdf", "description": "Fill: PDF forms", "license": "MIT"} and body == "# Hi\n"
    meta, _ = parse_front_matter("---\nname: x\ndescription: >\n  Folded over\n  two lines.\n---\nbody")
    assert meta["description"] == "Folded over two lines."
    assert parse_front_matter("no front matter") == ({}, "no front matter")


def test_library_folder_or_single_skill(tmp_path):
    lib = tmp_path / "lib"
    make_skill(lib, "a", "Does A.")
    single = make_skill(tmp_path / "other", "b", "Does B.")
    (lib / "not-a-skill").mkdir()
    s = Skills(tmp_path / "ws-skills", [lib, single])
    assert [(k.name, k.source) for k in s.all()] == [("a", "library"), ("b", "library")]


def test_duplicate_library_names_are_an_error(tmp_path):
    make_skill(tmp_path / "one", "same", "x")
    make_skill(tmp_path / "two", "same", "y")
    with pytest.raises(SkillConflict, match="two skills are called 'same'"):
        Skills(tmp_path / "ws", [tmp_path / "one", tmp_path / "two"])


def test_write_validates_and_protects_the_library(tmp_path):
    make_skill(tmp_path / "lib", "shipped", "x")
    s = Skills(tmp_path / "ws", [tmp_path / "lib"])
    with pytest.raises(ValueError, match="lowercase words joined by hyphens"):
        s.write("Split Bill", "d", "i")
    with pytest.raises(ValueError, match="one-line description"):
        s.write("ok", "  ", "i")
    with pytest.raises(SkillConflict, match="library skill"):
        s.write("shipped", "d", "i")
    with pytest.raises(SyntaxError):
        s.write("broken", "d", "i", code="def (:")
    skill = s.write("mine", 'Says "hi": politely', "Wave.")
    assert skill.description == 'Says "hi": politely' and s.get("mine").instructions() == "Wave."


def test_agent_reads_uses_and_lists_skills(tmp_path):
    lib = tmp_path / "lib"
    d = make_skill(lib, "greet", "Greet people warmly. Use for any greeting.", body="Call greet(name).",
                   code='def greet(name):\n    """A warm hello."""\n    return f"Hello, {name}!"\n\n'
                        'def _helper():\n    pass\n\n'
                        'def reply(message):\n    pass\n')
    (d / "phrases.txt").write_text("Howdy")
    outputs = []
    model = ScriptedModel([
        'print(read_skill("greet"))\nprint(read_skill("greet", "phrases.txt"))\n'
        'print(use_skill("greet"))\nprint(greet("Ada"))',
        'reply(greet("Ada")); stop("x")',
    ])
    agent = Agent(tmp_path / "ws", model, skills=[lib],
                  on_event=lambda k, data: outputs.append(data.get("output")) if k == "step" else None)
    agent.send("say hi to Ada")
    result = agent.wake()
    out = outputs[0]
    assert "Call greet(name)." in out and "files in this skill: phrases.txt" in out and "Howdy" in out
    assert "greet(name)  A warm hello." in out and "_helper" not in out.split("loaded")[1]
    assert "not loaded, would hide a tool of the same name: reply" in out
    assert "Hello, Ada!" in out and result.replies == ["Hello, Ada!"]
    assert "--- skills ---\n- greet: Greet people warmly. Use for any greeting. [has code: use_skill()]" \
        in model.calls[0][1]["content"]


def test_skill_written_in_one_wake_is_listed_and_usable_in_a_new_agent(tmp_path):
    first = Agent(tmp_path / "ws", ScriptedModel([
        'print(write_skill("double", "Double a number. Use when asked to double.", "use it",\n'
        '                  code="def double(x):\\n    return 2 * x\\n"))\nreply("saved"); stop("x")']))
    first.send("learn doubling")
    first.wake()
    model = ScriptedModel(['use_skill("double"); reply(str(double(21))); stop("x")'])
    second = Agent(tmp_path / "ws", model)                     # a restart
    second.send("double 21")
    assert second.wake().replies == ["42"]
    assert "- double: Double a number." in model.calls[0][1]["content"]


def test_unknown_skill_names_the_ones_that_exist(tmp_path):
    outputs = []
    agent = Agent(tmp_path / "ws", ScriptedModel(['read_skill("nope")', 'reply("x"); stop("x")']),
                  on_event=lambda k, data: outputs.append(data.get("output")) if k == "step" else None)
    agent.skills.write("real-one", "d", "i")
    agent.send("go")
    agent.wake()
    assert "no skill called 'nope' (skills: real-one)" in outputs[0]


def test_skill_without_code(tmp_path):
    agent = Agent(tmp_path / "ws", ScriptedModel([]))
    agent.skills.write("words-only", "d", "i")
    agent._env = {}
    assert agent._use_skill("words-only").startswith("[skill 'words-only' has no code]")
