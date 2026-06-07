"""Tools: wrap a plain Python function so an agent can call it.

    @tool
    def add(a: int, b: int) -> int:
        "Add two numbers."
        return a + b

The decorator derives the tool name (function name), description (first docstring
line), and a human-readable signature for the prompt. Call it with a JSON object
of arguments, a bare value (single-argument tools), or nothing.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., Any]
    signature: str = ""

    def call(self, raw_input: str | dict | None) -> Any:
        """Run the tool from a raw model-provided argument string/object."""
        args = _coerce(raw_input)
        if isinstance(args, dict):
            return self.func(**args)
        if args is None or args == "":
            return self.func()
        return self.func(args)


def _coerce(raw: str | dict | None) -> Any:
    if raw is None or isinstance(raw, dict):
        return raw
    text = raw.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return text  # a bare string argument


def tool(_func: Callable | None = None, *, name: str | None = None,
         description: str | None = None) -> Tool | Callable[[Callable], Tool]:
    """Turn a function into a :class:`Tool` (usable bare or with arguments)."""
    def make(func: Callable[..., Any]) -> Tool:
        doc = (func.__doc__ or "").strip()
        desc = description or (doc.splitlines()[0] if doc else func.__name__)
        try:
            sig = f"{func.__name__}{inspect.signature(func)}"
        except (ValueError, TypeError):
            sig = func.__name__
        return Tool(name=name or func.__name__, description=desc, func=func, signature=sig)

    return make(_func) if callable(_func) else make
