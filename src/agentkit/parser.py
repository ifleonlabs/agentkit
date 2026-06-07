"""Parsing a model turn into either a tool action or a final answer."""

from __future__ import annotations

import re
from dataclasses import dataclass

_FINAL = re.compile(r"Final Answer:\s*(.+)", re.IGNORECASE | re.DOTALL)
_ACTION = re.compile(r"Action:\s*([^\n]+)", re.IGNORECASE)
_INPUT = re.compile(r"Action Input:\s*(.+)", re.IGNORECASE | re.DOTALL)
_THOUGHT = re.compile(r"Thought:\s*([^\n]+)", re.IGNORECASE)


@dataclass
class Parsed:
    kind: str            # "final" | "action" | "none"
    thought: str = ""
    answer: str = ""     # for final
    action: str = ""     # for action
    action_input: str = ""


def parse(text: str) -> Parsed:
    thought_m = _THOUGHT.search(text)
    thought = thought_m.group(1).strip() if thought_m else ""

    final_m = _FINAL.search(text)
    if final_m:
        return Parsed("final", thought=thought, answer=final_m.group(1).strip())

    action_m = _ACTION.search(text)
    if action_m:
        # Don't let "Action Input:" leak into the action name.
        name = action_m.group(1).strip().split("Action Input:")[0].strip()
        input_m = _INPUT.search(text)
        raw = input_m.group(1).strip() if input_m else ""
        return Parsed("action", thought=thought, action=name, action_input=raw)

    return Parsed("none", thought=thought)
