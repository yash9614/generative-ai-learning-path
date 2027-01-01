# Build an Agent from Scratch: Chain-of-Thought + Tool Calling (Weather Agent)

> Source inspiration: `full-stack-ai-with-python/weather_agent` (`main.py`, `agent.py`) from the reference repo [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/full-stack-ai-with-python).

This shows what an "agent" really is under the hood — **before** using LangChain/LangGraph abstractions: a prompt that defines steps, a structured JSON output, a loop, and a dictionary of Python functions (tools).

---

## 1. The Problem: LLMs Can't Know Live Data

`weather_agent/main.py` simply sends the question to the model. Ask *"What is the weather in Delhi right now?"* and the model cannot know — it has no live data. The fix: give it a **tool**.

```python
import requests

def get_weather(city: str):
    url = f"https://wttr.in/{city.lower()}?format=%C+%t"
    response = requests.get(url, timeout=10)
    if response.status_code == 200:
        return f"The weather in {city} is {response.text}"
    return "Something went wrong"
```

---

## 2. The Agent Loop (START → PLAN → TOOL → OBSERVE → OUTPUT)

```
User input
   │
   ▼
┌──────────── LLM (structured JSON step) ────────────┐
│  PLAN  ──► print, loop again                       │
│  TOOL  ──► run Python function ──► append OBSERVE ─┼──► loop again
│  OUTPUT ─► print final answer, stop                │
└────────────────────────────────────────────────────┘
```

| Step | Who produces it | Meaning |
|------|-----------------|---------|
| `START` | User input | Beginning of a query |
| `PLAN` | Model | One reasoning step (can repeat) |
| `TOOL` | Model | "Call tool X with input Y" |
| `OBSERVE` | **Your code** | Result of running the tool, fed back to the model |
| `OUTPUT` | Model | Final answer for the user |

---

## 3. Code

```python
import json, requests
from typing import Optional, Literal
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

import os
load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
client = OpenAI()

def get_weather(city: str):
    url = f"https://wttr.in/{city.lower()}?format=%C+%t"
    r = requests.get(url, timeout=10)
    return f"The weather in {city} is {r.text}" if r.status_code == 200 else "Something went wrong"

available_tools = {
    "get_weather": get_weather,
}

SYSTEM_PROMPT = """
You're an expert AI Assistant in resolving user queries using chain of thought.
You work on START, PLAN and OUTPUT steps.
You need to first PLAN what needs to be done. The PLAN can be multiple steps.
Once you think enough PLAN has been done, finally you can give an OUTPUT.
You can also call a tool if required from the list of available tools.
For every tool call, wait for the OBSERVE step, which is the output from the called tool.

Rules:
- Strictly follow the given JSON output format
- Only run one step at a time.
- Sequence: START (user input), PLAN (can repeat), TOOL when needed, finally OUTPUT.

Output JSON Format:
{ "step": "START" | "PLAN" | "TOOL" | "OUTPUT", "content": "string", "tool": "string", "input": "string" }

Available Tools:
- get_weather(city: str): Takes a city name and returns the weather info about the city.

Example:
START: What is the weather of Delhi?
PLAN: { "step": "PLAN", "content": "The user wants the weather of Delhi" }
PLAN: { "step": "PLAN", "content": "The get_weather tool is available for this query" }
TOOL: { "step": "TOOL", "tool": "get_weather", "input": "delhi" }
OBSERVE: { "step": "OBSERVE", "tool": "get_weather", "output": "The temp of delhi is cloudy with 20 C" }
PLAN: { "step": "PLAN", "content": "Great, I got the weather info about delhi" }
OUTPUT: { "step": "OUTPUT", "content": "The current weather in delhi is 20 C with some cloudy sky." }
"""

class AgentStep(BaseModel):
    step: Literal["START", "PLAN", "TOOL", "OUTPUT"] = Field(..., description="The step type")
    content: Optional[str] = Field(None, description="Optional text content for the step")
    tool: Optional[str] = Field(None, description="The name of the tool to call")
    input: Optional[str] = Field(None, description="The input for the tool")

messages = [{"role": "system", "content": SYSTEM_PROMPT}]
MAX_STEPS = 15

while True:
    messages.append({"role": "user", "content": input("> ")})

    for _ in range(MAX_STEPS):
        response = client.chat.completions.parse(
            model=OPENAI_MODEL,
            response_format=AgentStep,          # structured output via Pydantic
            messages=messages,
        )
        msg = response.choices[0].message
        messages.append({"role": "assistant", "content": msg.content})
        step = msg.parsed

        if step.step == "PLAN":
            print("PLAN:", step.content)
        elif step.step == "TOOL":
            print(f"TOOL: {step.tool}({step.input})")
            tool_fn = available_tools.get(step.tool)
            output = tool_fn(step.input) if tool_fn else f"Unknown tool: {step.tool}"
            messages.append({
                "role": "developer",            # tool observation fed back to the model
                "content": json.dumps({"step": "OBSERVE", "tool": step.tool,
                                       "input": step.input, "output": output}),
            })
        elif step.step == "OUTPUT":
            print("AI:", step.content)
            break
    else:
        print("Stopped: reached MAX_STEPS without OUTPUT")
```

The `messages` list persists across user turns, so this agent also keeps **conversation history**.

---

## 4. Safety Warning: Never Expose Arbitrary Command Execution

The reference agent also registers:

```python
def run_command(cmd: str):
    return os.system(cmd)   # executes ANY shell command the model chooses
```

This lets the model (or a prompt injection hidden in user input or tool output) run arbitrary commands on your machine. For learning or production:
- Do **not** give agents unrestricted shell access.
- If system actions are needed, use an **allow-list** of specific safe operations, validate arguments, run in a sandbox/container, and require **human approval** for side effects.
- Treat tool outputs and retrieved documents as untrusted input.

---

## 5. Prompted Agent Loop vs Native Tool Calling

| | Prompted CoT loop (this page) | Native function/tool calling |
|--|--|--|
| How tools are described | Text in the system prompt | JSON schema passed in `tools=[...]` |
| How a call is expressed | Model writes `{"step": "TOOL", ...}` | Model returns structured `tool_calls` |
| Output format | You enforce JSON / Pydantic | Provider enforces tool-call format |
| Visibility of reasoning | Explicit PLAN steps | Usually hidden |
| Reliability | Depends on prompt discipline | Generally more reliable, parallel calls supported |
| Best for | Learning how agents work; custom step control | Production agents, LangGraph `ToolNode` |

Both follow the same cycle: **decide → act → observe → repeat → answer** (the ReAct idea).

---

## Practice
1. Run the weather agent and trace each PLAN/TOOL/OBSERVE step.
2. Add a second safe tool (e.g. `get_time(timezone)`) and describe it in the prompt.
3. Make the agent handle a tool error gracefully.
4. Rebuild the same agent with native tool calling or LangGraph and compare.

## Important Questions
See [IMPORTANT-QUESTIONS.md → Agents](../IMPORTANT-QUESTIONS.md#4-agents--langgraph).

**Back to:** [04-Agents-and-LangGraph](README.md)
