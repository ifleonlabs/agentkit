"""A tiny offline demo of agentkit — a 2-tool agent solving (2 + 3) * 4.

The model's turns are scripted via llmkit's mock so it runs with no API key.
With a key set, use ``Agent([add, multiply], model="opus")`` and it calls Claude.

    python main.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from llmkit import LLM  # noqa: E402

from agentkit import Agent, tool  # noqa: E402


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


def main() -> None:
    turns = iter([
        'Thought: First add 2 and 3.\nAction: add\nAction Input: {"a": 2, "b": 3}',
        'Thought: Now multiply the result by 4.\nAction: multiply\nAction Input: {"a": 5, "b": 4}',
        "Thought: That's the answer.\nFinal Answer: 20",
    ])
    llm = LLM.mock(responder=lambda messages: next(turns))

    agent = Agent([add, multiply], llm=llm,
                  on_step=lambda s: print(f"  · {s.action}({s.action_input}) -> {s.observation}"))
    result = agent.run("Compute (2 + 3) * 4")

    print(f"\nAnswer: {result.answer}  ({result.tool_calls} tool calls)")


if __name__ == "__main__":
    main()
