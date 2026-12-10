"""Memory: a bounded core shown every wake, and recall() over everything else."""

import json

from plato import Agent, Config, ScriptedModel, Workspace
from plato.memory import Chunk, Memory, Recall, tokens


def mem(tmp_path, **kw):
    return Memory(Workspace(tmp_path / "ws"), **kw)


def test_tokens_drop_stopwords_and_fold_plurals():
    assert tokens("When are the Visits?") == ["visit"]
    assert tokens("glass class") == ["glass", "class"]


def test_plain_remember_is_searched_not_shown(tmp_path):
    m = mem(tmp_path)
    assert m.remember("Ines visits on 14 March").startswith("remembered as m-")
    assert m.core() == ""
    assert m.remember("Ines visits on 14 March") == "already remembered"
    (hit,) = m.search("ines")
    assert hit.source == "memory" and hit.text == "Ines visits on 14 March"


def test_core_memory_has_a_limit_and_says_what_to_do(tmp_path):
    m = mem(tmp_path, core_limit=60)
    assert "core" in m.remember("The user is called Ada.", core=True)
    refused = m.remember("Ada likes long walks on the beach in autumn.", core=True)
    assert refused.startswith("[core memory is full") and "forget()" in refused
    assert "Ada likes long walks" not in m.core()


def test_forget_by_id_and_by_core_text(tmp_path):
    m = mem(tmp_path)
    fid = m.remember("The wifi password is on the fridge").split()[2]
    m.remember("Ada prefers tea", core=True)
    m.remember("Ada lives in Oslo", core=True)
    assert m.forget(fid) == f"forgot {fid}" and m.facts() == []
    assert "2 core lines match" in m.forget("Ada")
    assert m.forget("tea").startswith("forgot from core memory") and "tea" not in m.core()
    assert m.forget("nope").startswith("[nothing matches")


def test_search_covers_files_log_and_channel_history(tmp_path):
    ws = Workspace(tmp_path / "ws")
    (ws.files / "notes").mkdir()
    (ws.files / "notes" / "trip.md").write_text("# Trip\n\nPacking.\n\nThe ferry leaves Bergen at 07:30.\n")
    (ws.files / "photo.png").write_bytes(b"\x89PNG ferry")
    ws.log("Booked the ferry tickets.")
    (ws.root / "channels").mkdir()
    (ws.root / "channels" / "chat.jsonl").write_text(json.dumps(
        {"event_id": "e1", "surface": "chat", "actor_type": "human", "actor_id": "ada",
         "text": "Remember the ferry is cash only", "created_at": "2026-12-01T10:00:00+00:00"}) + "\n")
    hits = Memory(ws).search("ferry")
    assert {h.source for h in hits} == {"files", "log", "chat"}
    (f,) = [h for h in hits if h.source == "files"]
    assert f.label().startswith("[files/notes/trip.md:1 ")   # a short file is one chunk
    assert Memory(ws).search("ferry", source="chat")[0].text == "ada: Remember the ferry is cash only"
    assert Memory(ws).search("ferry", exclude={"e1"}, source="chat") == []


def test_long_files_split_on_paragraphs_with_line_numbers(tmp_path):
    ws = Workspace(tmp_path / "ws")
    para = "word " * 120
    (ws.files / "big.md").write_text(f"{para}\n\n{para}\n\nThe ferry leaves at noon.\n")
    refs = [c.ref for c in Memory(ws).chunks() if c.source == "files"]
    assert refs == ["big.md:1", "big.md:3"]   # paragraphs packed up to ~800 chars
    (hit,) = Memory(ws).search("ferry noon")
    assert "ferry leaves at noon" in hit.text and hit.ref == "big.md:3"


def test_ranking_prefers_more_matching_words(tmp_path):
    m = mem(tmp_path)
    m.remember("Dentist appointment on Tuesday")
    m.remember("Ines dentist appointment moved to Friday")
    assert m.search("Ines dentist")[0].text.startswith("Ines")
    assert "nothing found" in m.render_search("volcano")


def test_long_chunks_are_shown_as_a_snippet_around_the_hit(tmp_path):
    ws = Workspace(tmp_path / "ws")
    (ws.files / "long.md").write_text("filler words here. " * 40 + "The secret code is 4417. " + "more. " * 40)
    out = Memory(ws).render_search("secret code")
    assert "secret code is 4417" in out and out.count("…") >= 1 and len(out) < 450


def test_a_custom_ranker_plugs_in(tmp_path):
    class Newest(Recall):
        def rank(self, query, chunks, limit):
            return sorted(chunks, key=lambda c: c.at, reverse=True)[:limit]

    m = mem(tmp_path, recall=Newest())
    m.remember("first")
    assert [c.text for c in m.search("anything")] == ["first"]
    assert isinstance(m.search("x")[0], Chunk)


def test_agent_tools_and_wake_context(tmp_path):
    model = ScriptedModel([
        'print(remember("Ada is allergic to peanuts"))\n'
        'print(remember("Ada is called Ada", core=True))\nreply("noted"); stop("x")',
        'print(recall("peanut allergy"))\nreply("yes"); stop("x")',
    ])
    outputs = []
    agent = Agent(tmp_path / "ws", model, config=Config(core_memory_chars=1000),
                  on_event=lambda k, d: outputs.append(d.get("output")) if k == "step" else None)
    agent.send("I'm allergic to peanuts")
    agent.wake()
    agent.send("Any allergies I told you about?")
    agent.wake()
    assert "[memory m-" in outputs[1] and "Ada is allergic to peanuts" in outputs[1]
    assert "Any allergies" not in outputs[1]          # not the question it is answering
    context = model.calls[1][1]["content"]
    assert "- Ada is called Ada" in context and "allergic" not in context.split("--- todo")[0]
    assert "(1 more saved fact; recall(query) searches" in context
