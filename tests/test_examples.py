"""Every example runs from the command line, as a person would run it, with no
model key (a scripted stand-in plays the model). The documents and memory
examples are checked across separate processes, so persistence is real."""

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


@pytest.fixture(autouse=True)
def fresh_workspaces():
    shutil.rmtree(EXAMPLES / "workspace", ignore_errors=True)
    yield
    shutil.rmtree(EXAMPLES / "workspace", ignore_errors=True)


def example_env():
    """No model key, and plato importable even where it isn't pip-installed."""
    env = {k: v for k, v in os.environ.items() if k != "PLATO_MODEL"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    return env


def run(script, *args):
    env = example_env()
    out = subprocess.run([sys.executable, str(EXAMPLES / script), *args], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_hello():
    assert "agent › Hello! I am a scripted stand-in" in run("hello.py")


def test_add_a_tool_calls_the_tool():
    assert "agent › Oslo: rain likely tomorrow, 4–7 °C. Yes, take an umbrella." in run("add_a_tool.py")


def test_add_a_channel_answers_by_email():
    out = run("add_a_channel.py")
    assert "agent sent to ada@example.com: Re: Tuesday?" in out and "Tuesday at 10 works" in out


def test_documents_persist_between_runs():
    first = run("documents.py", "write", "Draft a packing list for Oslo")
    assert "agent › Wrote packing-list.md." in first and "- wool socks" in first
    second = run("documents.py", "revise", "Add rain gear")                # a new process
    assert "(it had 5 lines)" in second                                    # it read what run 1 wrote
    assert "- wool socks\n- rain jacket\n- small umbrella" in run("documents.py", "show")


def test_memory_persists_between_runs():
    run("memory.py", "tell", "I'm Ada. I'm vegetarian and I prefer metric units.")
    answer = run("memory.py", "ask", "Suggest a dinner for Saturday")      # a new process
    assert "From memory: - The user is called Ada. - Ada is vegetarian and prefers metric units." in answer
    assert "Ada is vegetarian" in run("memory.py", "show")


def test_saved_facts_are_found_by_search_in_a_later_run():
    run("memory.py", "note", "My sister Ines visits on 14 March")
    run("memory.py", "note", "The car is due for its service in May")
    found = run("memory.py", "find", "When is Ines coming?")              # a new process
    assert "I found: [memory m-" in found and "Ines visits on 14 March" in found
    assert "car" not in found.splitlines()[-1]
    shown = run("memory.py", "show")
    assert "saved facts" in shown and "The car is due" in shown
    run("memory.py", "reset")
    assert "(none)" in run("memory.py", "show")


def test_always_on_takes_follow_ups_mid_thought():
    env = example_env()
    proc = subprocess.Popen([sys.executable, str(EXAMPLES / "always_on.py")], cwd=ROOT, env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    seen: list[str] = []
    threading.Thread(target=lambda: seen.extend(iter(proc.stdout.readline, "")), daemon=True).start()
    proc.stdin.write("plan a dinner party\n")
    proc.stdin.flush()
    deadline = time.time() + 20
    while not any("Thinking" in s for s in seen) and time.time() < deadline:
        time.sleep(0.05)
    proc.stdin.write("one guest is vegetarian\n")                          # typed while it thinks
    proc.stdin.flush()
    while not any("Got:" in s for s in seen) and time.time() < deadline:
        time.sleep(0.05)
    proc.stdin.close()
    proc.wait(timeout=10)
    assert "agent › Got: plan a dinner party / one guest is vegetarian\n" in seen     # one run, both answered


def test_schedule_set_in_one_run_fires_in_the_next():
    first = run("schedules.py", "set", "Remind me to stretch in a few seconds")
    assert "agent › Sure, I will remind you" in first and "stretch" in first.splitlines()[-1]
    assert "stretch" in run("schedules.py", "list")                       # stored, nothing running
    fired = run("schedules.py", "run")                                     # a new process
    assert "agent › Reminder: Tell the user it is time to stand up and stretch." in fired
    assert "(no schedules)" in run("schedules.py", "list")                 # a one-off is gone


def test_shipped_skill_and_a_skill_the_agent_wrote_in_an_earlier_run():
    assert "unit-convert   (library)" in run("skills.py", "list")
    assert "agent › 26.2 mi is 42.16 km." in run("skills.py", "ask", "How many km is 26.2 miles?")
    run("skills.py", "teach", "Add 10% tip, then split evenly")
    assert "split-bill     (workspace)" in run("skills.py", "list")
    split = run("skills.py", "ask", "Split 87.50 between 3 people")        # a new process
    assert "agent › With the 10% tip, that's 32.09 each" in split


def test_held_email_is_approved_in_a_later_run():
    asked = run("approval.py", "ask", "Email Ada the agenda for Monday")
    assert "agent › Approval needed (a-" in asked and "(outbox: 0 email(s) sent so far)" in asked
    approval_id = run("approval.py", "pending").split()[0]
    approved = run("approval.py", "approve", approval_id)                 # a new process
    assert "agent › Done: the agenda is sent to Ada." in approved and "To: ada@example.com" in approved
    assert "(nothing is waiting)" in run("approval.py", "pending")
    again = subprocess.run([sys.executable, str(EXAMPLES / "approval.py"), "approve", approval_id],
                           cwd=ROOT, env=example_env(), capture_output=True, text=True, timeout=60)
    assert again.returncode == 1 and "was already approved" in again.stderr


def test_rejected_email_is_not_sent_and_the_note_reaches_the_agent():
    run("approval.py", "ask", "Email Ada")
    approval_id = run("approval.py", "pending").split()[0]
    rejected = run("approval.py", "reject", approval_id, "Wait until Friday")
    assert 'You said: "Wait until Friday"' in rejected and "(outbox: empty)" in rejected


def test_mcp_write_waits_for_approval_and_reads_run_at_once():
    pytest.importorskip("mcp")
    asked = run("mcp_tools.py", "ask", "Add a note: buy milk")
    assert "agent › Approval needed (a-" in asked and "notes.add_note(text='buy milk')" in asked
    approval_id = run("mcp_tools.py", "pending").split()[0]
    assert "agent › Done, the note is added." in run("mcp_tools.py", "approve", approval_id)
    assert "agent › Your notes: buy milk" in run("mcp_tools.py", "ask", "What's on my notes?")


def test_api_example_drives_the_agent_over_http():
    out = run("api.py", "What should I pack for Oslo?")
    assert "woke the agent = True (chat-message)" in out
    assert "agent › Layers, a waterproof jacket" in out and "[stream] dormant (stopped)" in out
    assert "chat history now has 2 messages" in out
