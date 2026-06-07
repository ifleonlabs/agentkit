"""agentkit — a small tool-calling agent loop (ReAct) on top of llmkit."""

from .agent import Agent
from .models import AgentResult, Step
from .parser import Parsed, parse
from .tools import Tool, tool

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "Tool",
    "tool",
    "AgentResult",
    "Step",
    "parse",
    "Parsed",
]
