"""Tools: explicit registration, clash errors, and the catalogue the model sees."""

import pytest

from plato import Agent, Channel, ScriptedModel, ToolConflict, ToolRegistry, tool


@tool(group="Weather")
def forecast(city: str, days: int = 1) -> str:
    """Get the weather forecast for a city.

    Args:
        city: The city name, e.g. "Oslo".
        days: How many days ahead,
            from 1 to 7.

    Returns:
        A one-line forecast.
    """
    return f"{city}: sunny for {days} day(s)"


def catalogue(agent):
    return agent.tool_schema["function"]["description"]


def test_tool_only_marks_a_function_nothing_is_global(tmp_path):
    assert forecast("Oslo") == "Oslo: sunny for 1 day(s)"           # still a plain function
    agent = Agent(tmp_path / "a", ScriptedModel([]))
    assert "forecast" not in agent.registry                          # not picked up implicitly
    agent = Agent(tmp_path / "b", ScriptedModel([]), tools=[forecast])
    assert "forecast" in agent.registry and "-- Weather --" in catalogue(agent)


def test_tools_accepts_a_function_a_list_or_a_registry(tmp_path):
    reg = ToolRegistry()
    reg.add(lambda: "pong", name="ping")
    for tools in (forecast, [forecast], [reg, forecast]):
        assert "forecast" in Agent(tmp_path / "w", ScriptedModel([]), tools=tools).registry
    assert "ping" in Agent(tmp_path / "w2", ScriptedModel([]), tools=reg).registry


def test_catalogue_shows_types_return_and_argument_docs(tmp_path):
    text = catalogue(Agent(tmp_path / "ws", ScriptedModel([]), tools=[forecast]))
    assert "forecast(city: str, days: int = 1) -> str  Get the weather forecast for a city." in text
    assert '      city: The city name, e.g. "Oslo".' in text
    assert "      days: How many days ahead, from 1 to 7." in text      # continuation lines joined
    assert "A one-line forecast" not in text                         # Returns: is not an argument


def test_a_name_used_twice_is_an_error_naming_both_sources(tmp_path):
    @tool(name="write_file")
    def my_write(path: str) -> str:
        """Shadow the built-in."""
        return path

    with pytest.raises(ToolConflict, match="one from built-in, one from Agent\\(tools=...\\)"):
        Agent(tmp_path / "ws", ScriptedModel([]), tools=[my_write])


def test_two_channels_with_the_same_tool_name_clash(tmp_path):
    class A(Channel):
        name = "a"

        def tools(self):
            reg = ToolRegistry()
            reg.add(lambda: "a", name="post")
            return reg

    class B(A):
        name = "b"

        def tools(self):
            reg = ToolRegistry()
            reg.add(lambda: "b", name="post")
            return reg

    with pytest.raises(ToolConflict, match="one from channel 'a', one from channel 'b'"):
        Agent(tmp_path / "ws", ScriptedModel([]), channels=[A(), B()])


def test_renaming_resolves_a_clash(tmp_path):
    @tool(name="write_draft")
    def write_file(path: str) -> str:
        """Write a draft somewhere else."""
        return path

    assert "write_draft" in Agent(tmp_path / "ws", ScriptedModel([]), tools=[write_file]).registry


def test_async_tools_are_rejected_up_front():
    async def fetch(url: str) -> str:
        return url

    with pytest.raises(TypeError, match="is async"):
        tool(fetch)
    with pytest.raises(TypeError, match="is async"):
        ToolRegistry().add(fetch)


def test_the_agent_can_call_an_explicit_tool(tmp_path):
    agent = Agent(tmp_path / "ws", ScriptedModel(['reply(forecast("Oslo", days=2)); stop("x")']), tools=[forecast])
    agent.send("weather?")
    assert agent.wake().replies == ["Oslo: sunny for 2 day(s)"]
