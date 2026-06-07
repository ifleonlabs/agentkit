# agentkit

A small **tool-calling agent loop** on top of [llmkit](https://github.com/ifleonlabs/llmkit). Register a few Python functions as tools, hand them to an agent, and it reasons step by step — calling tools and observing results — until it answers (the **ReAct** pattern).

This is **project #17** in a series and an **engine part**. It completes the AI stack:

> **llmkit** (call the model) · **ragstore** (retrieve context) · **agentkit** (give the model tools and let it act)

Because it rides on llmkit's text interface, it runs — and is fully tested — **offline with no API key** by scripting the model's turns through llmkit's mock provider.

## Install

```bash
git clone https://github.com/ifleonlabs/agentkit.git
cd agentkit
uv sync
```

## Use it

```python
from agentkit import Agent, tool

@tool
def add(a: int, b: int) -> int:
    "Add two integers."
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    "Multiply two integers."
    return a * b

agent = Agent([add, multiply], model="opus")     # uses llmkit's LLM.from_env
result = agent.run("Compute (2 + 3) * 4")

print(result.answer)        # -> "20"
for step in result.steps:   # the reasoning trace
    print(step.action, step.action_input, "->", step.observation)
```

Without `ANTHROPIC_API_KEY`, llmkit uses its offline mock — so for a deterministic demo you script the turns:

```python
from llmkit import LLM

turns = iter([
    'Action: add\nAction Input: {"a": 2, "b": 3}',
    "Final Answer: 5",
])
Agent([add], llm=LLM.mock(responder=lambda msgs: next(turns))).run("2 + 3?")
```

## Tools

Any function becomes a tool with `@tool` — the name comes from the function, the description from its first docstring line, and the signature is shown to the model. Call conventions:

```python
add.call({"a": 1, "b": 2})     # JSON object of args
add.call('{"a": 1, "b": 2}')   # ...or a JSON string
shout.call("hello")            # ...or a bare value for single-argument tools
```

A tool that raises is caught and its error is fed back as the observation, so the model can recover instead of the run crashing.

## How the loop works

Each step the agent renders the task plus the running scratchpad, asks the model for its next move, and parses it:

```
Thought: I should add them.
Action: add
Action Input: {"a": 2, "b": 3}
        ⟵ agent runs the tool and appends:
Observation: 5
...
Thought: done.
Final Answer: 5
```

It repeats until the model gives a `Final Answer` (or replies with no protocol markers, taken as the answer), or until `max_steps` is reached — in which case `AgentResult.completed` is `False`.

## Why ReAct (and not the tool-use API)?

ReAct works over any text model through llmkit's simple interface, which keeps agentkit self-contained and trivially offline-testable. Swapping in Claude's native tool-use blocks (structured `tool_use`/`tool_result`) is a natural future upgrade — another seam.

## Development

```bash
uv sync
uv run pytest        # offline — ReAct turns scripted via the llmkit mock
python main.py       # a 2-tool agent solving (2 + 3) * 4, offline
```

## Project layout

```
agentkit/
├── pyproject.toml          # depends on llmkit (from GitHub)
├── main.py
├── src/agentkit/
│   ├── tools.py            # @tool decorator + Tool
│   ├── models.py           # Step / AgentResult
│   ├── prompt.py           # the ReAct prompt
│   ├── parser.py           # parse a turn -> action | final
│   └── agent.py            # the loop, over an llmkit LLM
└── tests/
```

## License

MIT
