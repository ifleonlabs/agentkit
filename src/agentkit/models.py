"""Result types for an agent run."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Step:
    """One think→act→observe cycle of the agent."""

    thought: str
    action: str
    action_input: str
    observation: str


@dataclass
class AgentResult:
    answer: str
    steps: list[Step] = field(default_factory=list)
    completed: bool = True   # False if it hit the step limit without finishing

    @property
    def tool_calls(self) -> int:
        return len(self.steps)

    def __str__(self) -> str:
        return self.answer
