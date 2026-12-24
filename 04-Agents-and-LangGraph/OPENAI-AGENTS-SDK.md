# OpenAI Agents SDK (with Groq / OpenAI-Compatible Models)

> Priority agent framework not previously covered in this repo. The SDK is provider-agnostic enough to run open-weight models on **Groq** through its OpenAI-compatible Chat Completions API.

Verified with `openai-agents==0.20.0` (agent construction verified offline; running conversations needs `GROQ_API_KEY`).

---

## 1. Core concepts

| Concept | Meaning |
|---------|---------|
| **Agent** | LLM + instructions + tools + handoffs + guardrails (+ optional `output_type`) |
| **Runner** | Executes the agent loop: model call → tool calls → handoffs → final output |
| **Function tool** | Python function exposed to the model via `@function_tool` (schema from type hints and docstring) |
| **Handoff** | One agent delegates to another specialist agent |
| **Guardrail** | Check on input or output that can trip a "tripwire" and stop the run |
| **Session** | Stores conversation history across runs (e.g. `SQLiteSession`) |
| **Tracing** | Records model calls, tool calls and handoffs |

```mermaid
flowchart LR
    U[User input] --> IG[Input guardrail]
    IG --> S[Support agent]
    S -->|tool call| T[get_order_status]
    T --> S
    S -->|handoff| RF[Refund specialist]
    S --> O[Final output]
    RF --> O
    SESS[(Session memory)] <--> S
```

## 2. Running on Groq

Use `OpenAIChatCompletionsModel` with an `AsyncOpenAI` client pointed at Groq. Disable default tracing if you are not sending traces to OpenAI.

```python
"""OpenAI Agents SDK on Groq (open-weight gpt-oss) via the OpenAI-compatible Chat Completions API."""
import asyncio
import os

from openai import AsyncOpenAI
from pydantic import BaseModel

from agents import (
    Agent, GuardrailFunctionOutput, OpenAIChatCompletionsModel, Runner,
    SQLiteSession, function_tool, handoff, input_guardrail, set_tracing_disabled,
)
from agents.exceptions import InputGuardrailTripwireTriggered

set_tracing_disabled(True)  # tracing exports to OpenAI's backend by default; disable when not using OpenAI

groq_client = AsyncOpenAI(base_url="https://api.groq.com/openai/v1",
                         api_key=os.environ.get("GROQ_API_KEY", "missing"))
groq_model = OpenAIChatCompletionsModel(model="openai/gpt-oss-20b", openai_client=groq_client)

ORDERS = {"A100": "shipped", "A101": "processing"}


@function_tool
def get_order_status(order_id: str) -> str:
    """Return the status of an order."""
    return ORDERS.get(order_id, "unknown order")


class GuardCheck(BaseModel):
    is_abusive: bool


guard_agent = Agent(name="Guard", instructions="Mark is_abusive=true if the message contains insults.",
                    output_type=GuardCheck, model=groq_model)


@input_guardrail
async def no_abuse(ctx, agent, user_input):
    result = await Runner.run(guard_agent, user_input, context=ctx.context)
    return GuardrailFunctionOutput(output_info=result.final_output,
                                   tripwire_triggered=result.final_output.is_abusive)


refund_agent = Agent(name="Refund specialist", handoff_description="Handles refund requests",
                     instructions="Explain the refund policy briefly.", model=groq_model)

support_agent = Agent(
    name="Support",
    instructions="Help customers. Use get_order_status for order questions. Hand off refund questions.",
    tools=[get_order_status],
    handoffs=[handoff(refund_agent)],
    input_guardrails=[no_abuse],
    model=groq_model,
)


async def main():
    session = SQLiteSession("customer-42")  # remembers conversation per session id (in memory here)
    try:
        r1 = await Runner.run(support_agent, "Where is order A100?", session=session)
        print("answer:", r1.final_output, "| last agent:", r1.last_agent.name)
        r2 = await Runner.run(support_agent, "And A101?", session=session)
        print("follow-up:", r2.final_output)
        r3 = await Runner.run(support_agent, "I want a refund for A100", session=session)
        print("handoff -> last agent:", r3.last_agent.name)
    except InputGuardrailTripwireTriggered:
        print("blocked by guardrail")


if __name__ == "__main__":
    print("agents:", support_agent.name, "tools:", [t.name for t in support_agent.tools],
          "handoffs:", len(support_agent.handoffs), "guardrails:", len(support_agent.input_guardrails))
    if os.environ.get("GROQ_API_KEY"):
        asyncio.run(main())
    else:
        print("set GROQ_API_KEY to run the conversation")
```

## 3. Key Patterns

- **Structured output:** set `output_type=MyPydanticModel` on an agent.
- **Handoffs:** list specialist agents in `handoffs=[...]` or wrap with `handoff(agent)`; give each a `handoff_description`.
- **Guardrails:** `@input_guardrail` / `@output_guardrail` return `GuardrailFunctionOutput(..., tripwire_triggered=...)`; handle `InputGuardrailTripwireTriggered`.
- **Sessions:** pass `session=SQLiteSession("user-42", "conversations.db")` to persist history.
- **Tools needing approval:** `@function_tool(needs_approval=True)` for human review of sensitive actions.

## 4. Comparison

| | OpenAI Agents SDK | LangGraph | CrewAI |
|---|---|---|---|
| Style | Lightweight agents, tools, handoffs | Explicit graph: state, nodes, edges | Role-based crews and flows |
| Control | Medium | High (checkpointing, interrupts, custom control flow) | Medium-high |
| Best for | Quick multi-agent handoff apps | Production workflows needing state and HITL | Role-based collaboration |

## Practice
1. Run the support agent on Groq and check which agent answered a refund question.
2. Add an output guardrail that blocks answers containing phone numbers.
3. Persist a session to a SQLite file and continue the conversation after restart.

**Back to:** [04-Agents-and-LangGraph](README.md) · [Main README](../README.md)

