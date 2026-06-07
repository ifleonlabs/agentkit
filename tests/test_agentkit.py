"""Offline tests for agentkit — the model's ReAct turns are scripted via the
llmkit mock provider, so no API key and no network are involved."""

from __future__ import annotations

from llmkit import LLM

from agentkit import Agent, parse, tool


# --- tools ---------------------------------------------------------------
@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def shout(text: str) -> str:
    """Uppercase a string."""
    return text.upper()


def test_tool_metadata_and_call():
    assert add.name == "add" and add.description == "Add two integers."
    assert "add(a" in add.signature
    assert add.call({"a": 1, "b": 2}) == 3          # dict args
    assert add.call('{"a": 4, "b": 5}') == 9        # JSON string
    assert shout.call("hi") == "HI"                 # bare single argument


# --- parser --------------------------------------------------------------
def test_parse_action_and_final():
    a = parse("Thought: do it\nAction: add\nAction Input: {\"a\": 1, \"b\": 2}")
    assert a.kind == "action" and a.action == "add" and a.thought == "do it"
    assert a.action_input.strip() == '{"a": 1, "b": 2}'

    f = parse("Thought: done\nFinal Answer: 42")
    assert f.kind == "final" and f.answer == "42"

    assert parse("just chatting").kind == "none"


# --- agent ---------------------------------------------------------------
def scripted(*turns):
    """A mock responder that returns each scripted model turn in order."""
    it = iter(turns)
    return lambda messages: next(it)


def test_agent_uses_tool_then_answers():
    llm = LLM.mock(responder=scripted(
        'Thought: add them.\nAction: add\nAction Input: {"a": 2, "b": 3}',
        "Thought: got it.\nFinal Answer: 5",
    ))
    result = Agent([add], llm=llm).run("what is 2 + 3?")
    assert result.answer == "5" and result.completed
    assert result.tool_calls == 1
    assert result.steps[0].action == "add" and result.steps[0].observation == "5"


def test_agent_reports_unknown_tool_then_recovers():
    llm = LLM.mock(responder=scripted(
        'Action: divide\nAction Input: {"a": 1, "b": 2}',
        "Final Answer: I cannot do that.",
    ))
    result = Agent([add], llm=llm).run("divide 1 by 2")
    assert "no tool named 'divide'" in result.steps[0].observation
    assert result.answer == "I cannot do that."


def test_agent_surfaces_tool_errors():
    @tool
    def boom(x: int) -> int:
        """Always fails."""
        raise ValueError("nope")

    llm = LLM.mock(responder=scripted(
        'Action: boom\nAction Input: {"x": 1}',
        "Final Answer: recovered",
    ))
    result = Agent([boom], llm=llm).run("trigger boom")
    assert "Error: ValueError: nope" in result.steps[0].observation
    assert result.answer == "recovered"


def test_agent_direct_answer_without_tools():
    llm = LLM.mock(responder=scripted("The capital of France is Paris."))
    result = Agent([], llm=llm).run("capital of France?")
    assert result.answer == "The capital of France is Paris."
    assert result.tool_calls == 0


def test_agent_stops_at_step_limit():
    # A model that loops forever calling a tool.
    @tool
    def noop() -> str:
        """Do nothing."""
        return "ok"

    llm = LLM.mock(responder=lambda m: "Action: noop\nAction Input: {}")
    result = Agent([noop], llm=llm, max_steps=3).run("loop")
    assert not result.completed and result.tool_calls == 3
    assert "step limit" in result.answer


def test_on_step_callback_fires():
    seen = []
    llm = LLM.mock(responder=scripted(
        'Action: add\nAction Input: {"a": 1, "b": 1}',
        "Final Answer: 2",
    ))
    Agent([add], llm=llm, on_step=seen.append).run("1+1")
    assert len(seen) == 1 and seen[0].action == "add"
