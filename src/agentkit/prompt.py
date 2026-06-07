"""Building the ReAct prompt that teaches the model the tool-use protocol."""

from __future__ import annotations

from .tools import Tool

INSTRUCTIONS = """\
You are an agent that solves the user's task by reasoning step by step and using \
tools when helpful.

Available tools:
{tools}

Use EXACTLY this format, one step at a time:

Thought: <your reasoning>
Action: <one tool name from the list>
Action Input: <a JSON object of arguments, e.g. {{"a": 1, "b": 2}}>

You will then be shown:
Observation: <the tool's result>

Repeat Thought/Action/Action Input as needed. When you can answer, respond with:

Thought: <your reasoning>
Final Answer: <the answer for the user>
"""


def render_tools(tools: list[Tool]) -> str:
    if not tools:
        return "(none)"
    return "\n".join(f"- {t.signature} — {t.description}" for t in tools)


def build_prompt(tools: list[Tool], task: str, scratchpad: str) -> str:
    head = INSTRUCTIONS.format(tools=render_tools(tools))
    body = f"\nTask: {task}\n"
    if scratchpad:
        body += f"\n{scratchpad}"
    body += "\nContinue with your next Thought."
    return head + body
