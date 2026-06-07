"""The Agent: a ReAct loop over an llmkit LLM.

Each step the agent renders the task + scratchpad, asks the model for its next
Thought/Action (or Final Answer), runs the requested tool, and appends the
observation — until the model answers or it hits ``max_steps``.

Because it rides on llmkit's text interface, it runs (and tests) fully offline
with ``LLM.mock`` — script the model's ReAct turns and assert what the agent did.
"""

from __future__ import annotations

from typing import Callable, Iterable

from llmkit import LLM

from .models import AgentResult, Step
from .parser import parse
from .prompt import build_prompt
from .tools import Tool


class Agent:
    def __init__(self, tools: Iterable[Tool] = (), *, llm: LLM | None = None,
                 model: str = "opus", max_steps: int = 8,
                 on_step: Callable[[Step], None] | None = None) -> None:
        self.tools = {t.name: t for t in tools}
        self.max_steps = max_steps
        self.on_step = on_step
        self._model = model
        self._llm = llm

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = LLM.from_env(model=self._model)
        return self._llm

    def add_tool(self, tool: Tool) -> "Agent":
        self.tools[tool.name] = tool
        return self

    def run(self, task: str) -> AgentResult:
        scratchpad = ""
        steps: list[Step] = []

        for _ in range(self.max_steps):
            text = str(self.llm.ask(build_prompt(list(self.tools.values()), task, scratchpad))).strip()
            parsed = parse(text)

            if parsed.kind == "final":
                return AgentResult(answer=parsed.answer, steps=steps, completed=True)

            if parsed.kind == "none":
                # No protocol markers — treat the whole reply as the answer.
                return AgentResult(answer=text, steps=steps, completed=True)

            observation = self._run_tool(parsed.action, parsed.action_input)
            step = Step(thought=parsed.thought, action=parsed.action,
                        action_input=parsed.action_input, observation=observation)
            steps.append(step)
            if self.on_step:
                self.on_step(step)
            scratchpad += f"{text}\nObservation: {observation}\n"

        return AgentResult(answer="Stopped: reached the step limit without a final answer.",
                           steps=steps, completed=False)

    def _run_tool(self, name: str, raw_input: str) -> str:
        tool = self.tools.get(name)
        if tool is None:
            available = ", ".join(self.tools) or "none"
            return f"Error: no tool named {name!r}. Available tools: {available}."
        try:
            return str(tool.call(raw_input))
        except Exception as exc:  # surface the error so the model can recover
            return f"Error: {type(exc).__name__}: {exc}"
