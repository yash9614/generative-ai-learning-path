# LangChain Agents: Tools, `create_agent`, Middleware, HITL & Deep Agents

> Combined from:
> - [telusko-aliens/agentic-ai-engineering-with-python](https://github.com/telusko-aliens/agentic-ai-engineering-with-python) — `LangChain Tools and Agents 30-08-2026`, `Tool Calling (Part-2) 05-09-2026`, `Agent Middleware 06-09-2026`, `Agent Middleware (Part - 2) 12-09-2026`, `CrewAI` sessions.
> - [sourangshupal/genai-langchain-tutorials](https://github.com/sourangshupal/genai-langchain-tutorials) — `06_AI_Agents_with_LangChain`.
> - [yash9614/agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path) — `LANGCHAIN-TOOLS-CREATE-AGENT-MIDDLEWARE.md`, `LANGCHAIN-AGENTS-REACT-TO-DEEP-AGENTS.md`, `CREWAI-CREWS-AND-FLOWS.md`.

## Safe by default

For optional projects 27, 28: apply these checks when extending the guide.

Keep history in an object owned by the application, keyed by user and session, rather than in a module-level list. Limit history length, delete sessions when they end, and derive the user id from authentication before exposing the service to multiple users.

```python
class SessionStore:
    """Create one store per application and pass it where needed."""

    def __init__(self, max_messages: int = 10):
        self.sessions = {}
        self.max_messages = max_messages

    def add(self, user_id: str, session_id: str, message: str) -> list[str]:
        # user_id must come from the authenticated user.
        history = self.sessions.setdefault((user_id, session_id), [])
        history.append(message)
        del history[:-self.max_messages]
        return list(history)
```

Complements [CoT Tool Agent](COT-TOOL-AGENT.md), [LangGraph Workflows & Checkpointing](LANGGRAPH-WORKFLOWS-CHECKPOINTING.md) and [Memory Agent with mem0](MEMORY-AGENT-MEM0.md).

An **agent = model + tools + harness**. The model decides which tool to use, tools do the work, and the harness runs the loop, tracks state and applies controls.

## 1. How LangChain agents evolved

| Era | API | Status | Note |
|-----|-----|--------|------|
| Early | `initialize_agent`, `AgentExecutor`, prompt-based `create_react_agent` | Legacy (`langchain-classic` / `langchain_classic`) | Parses **text** Thought/Action output: fragile parsing, wasted tokens, unvalidated arguments |
| LangGraph prebuilt | `langgraph.prebuilt.create_react_agent` | Deprecated in favour of `create_agent` | Graph-based tool loop |
| LangChain 1.0+ | `langchain.agents.create_agent` | **Current standard** | Native tool calling, middleware, structured output, checkpointers |
| Long tasks | `deepagents.create_deep_agent` | Harness on top | Planning, virtual filesystem, subagents |

Native tool calling returns structured `tool_calls` with tool name and typed arguments, so the harness executes them reliably instead of parsing text.

## 2. Why tools, and defining them

Models cannot know the current time and may miscalculate large multiplications. Tools give **live data and exact computation**.

```python
from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers and return the exact result."""
    return a * b

print(multiply.name, multiply.description, multiply.args)
```

- The **docstring** becomes the description the model reads to decide when to use the tool.
- **Type hints** define the argument schema; a Pydantic `args_schema` adds validation.
- Return helpful messages for missing data ("No order found with id ...") instead of raising.

### Pitfall: the `eval`-based calculator

The sourangshupal calculator tool restricts input to the characters `0123456789+-*/(). ` and then calls `eval(expression)`. The allow-list blocks names, but the input still comes from a model influenced by users or retrieved text. A safer tool parses and evaluates only arithmetic:

```python
import ast, operator

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.USub: operator.neg}

def safe_eval(expr: str):
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            op = OPS[type(node.op)]
            return op(ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            op = OPS[type(node.op)]
            return op(ev(node.operand))
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr, mode="eval"))
```

## 3. `bind_tools` and the manual loop

```python
model_with_tools = model.bind_tools([multiply, word_count])
reply = model_with_tools.invoke("How many words are in: LangChain makes agents simple")
print(reply.tool_calls)   # [{'name': 'word_count', 'args': {...}, 'id': ...}]
```

`bind_tools` does **not** run tools; it lets the model request them.

```python
from langchain_core.messages import HumanMessage, SystemMessage

tools_by_name = {t.name: t for t in tools}
messages = [SystemMessage(content="Use the tools when they fit."),
            HumanMessage(content="What time is it in Mumbai, and what is 98765 times 43210?")]

for step in range(1, 11):                     # step limit
    response = model_with_tools.invoke(messages)
    messages.append(response)
    if not response.tool_calls:
        print("Final answer:", response.content)
        break
    for call in response.tool_calls:          # may be several parallel calls
        messages.append(tools_by_name[call["name"]].invoke(call))   # ToolMessage
```

```mermaid
flowchart TD
    A[Messages: system + user] --> B[Model bound to tools]
    B --> C{tool_calls?}
    C -->|yes| D[Run each requested tool]
    D --> E[Append ToolMessage results]
    E --> B
    C -->|no| F[Final answer]
    B -. step limit .-> G[Stop safely]
```

Telusko reference pitfalls: in `tool_calling_loop.py`, `step += 1` sits **after** the loop, so a limit based on it would never trigger (a `for` loop with `range` avoids this); a `|n` typo prints literally instead of a newline; unknown tool names raise `KeyError`.

## 4. `create_agent`: the loop managed for you

```python
from langchain.agents import create_agent
import os

AGENT_MODEL = "openai:" + os.getenv("OPENAI_MODEL", "gpt-6-luna")

agent = create_agent(
    model=AGENT_MODEL,
    tools=[current_time, multiply],
    system_prompt="You are a helpful assistant. Use the tools when they fit.",
)
result = agent.invoke({"messages": [{"role": "user", "content": "What time is it in Mumbai?"}]})
print(result["messages"][-1].content)
```

Inspecting `result["messages"]` shows the trace: `HumanMessage` → `AIMessage` with tool calls → `ToolMessage` results → final `AIMessage`.

## 5. Memory per `thread_id`

```python
from langgraph.checkpoint.memory import InMemorySaver
import os

AGENT_MODEL = "openai:" + os.getenv("OPENAI_MODEL", "gpt-6-luna")

agent = create_agent(model=AGENT_MODEL, tools=[book_seat],
                     checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "vinay"}}
agent.invoke({"messages": [{"role": "user", "content": "My name is vinay"}]}, config=config)
agent.invoke({"messages": [{"role": "user", "content": "Book me a seat A12."}]}, config=config)
```

The same `thread_id` continues one conversation; a different one starts fresh. `InMemorySaver` is lost on restart — use a persistent checkpointer in production, and never share one thread id across users.

## 6. Streaming agent steps

```python
for chunk in agent.stream({"messages": [{"role": "user", "content": question}]},
                          stream_mode="updates"):
    for node, update in chunk.items():
        for message in update["messages"]:
            print(node, type(message).__name__, str(message.content)[:70])
```

`stream_mode="updates"` shows each step; `stream_mode="messages"` streams token chunks.

## 7. Structured agent output

```python
import os
AGENT_MODEL = "openai:" + os.getenv("OPENAI_MODEL", "gpt-6-luna")

class Reply(BaseModel):
    order_id: str
    intent: Literal["status", "delivery", "refund", "other"]
    message: str
    action_taken: str
    needs_human: bool

agent = create_agent(model=AGENT_MODEL, tools=[order_status, start_refund],
                     response_format=Reply)
reply = agent.invoke({"messages": [{"role": "user", "content": "Refund order 42"}]})["structured_response"]
```

The validated object is returned under `structured_response`, so the app can route, log or flag cases (`needs_human`) without parsing free text.

## 8. Middleware

Middleware hooks into the agent loop without rewriting it.

```mermaid
flowchart LR
    S[Agent state] --> BM[before_model]
    BM --> WM[wrap_model_call]
    WM --> M[Model]
    M --> WM
    WM --> AM[after_model]
    AM --> WT[wrap_tool_call]
    WT --> T[Tool]
    T --> WT
    WT --> S
```

| Hook | Runs | Typical uses |
|------|------|--------------|
| `@before_model` | Before each model call | Trim messages, guardrails, logging |
| `@wrap_model_call` | Around the model call | Change model, prompt or tools; timing |
| `@after_model` | After the model replies | Inspect tool calls, update custom state |
| `@wrap_tool_call` | Around each tool execution | Logging, retries, access checks |
| `@dynamic_prompt` | Builds the system prompt per call | Personalise by user or context |

### Dynamic behaviour

- **Model routing:** `request.override(model=chosen)` inside `@wrap_model_call` sends easy questions to a cheaper model and hard ones to a stronger model. Keyword rules are simple but brittle.
- **Tool selection:** offer delivery tools for delivery questions and money tools for refunds — fewer irrelevant tools and **least privilege**. Keyword matching can hide a needed tool.
- **Dynamic prompt:** `@dynamic_prompt` reads `request.runtime.context` (declared with `context_schema`) to adapt answers for premium vs free customers or language.
- **Custom state:** subclass `AgentState` and `AgentMiddleware` to count tool uses or flag actions such as `refund_started`.

### Built-in middleware

| Middleware | What it does | Key settings |
|------------|--------------|--------------|
| `HumanInTheLoopMiddleware` | Pause before selected tools for approval | `interrupt_on={"tool": True}` |
| `SummarizationMiddleware` | Summarise older messages | `trigger=("messages", 8)`, `keep=("messages", 4)` |
| `ToolRetryMiddleware` / `ModelRetryMiddleware` | Retry transient failures with backoff | `max_retries`, `backoff_factor` |
| `ModelFallbackMiddleware` | Fall back to another model | Backup model |
| `PIIMiddleware` | Redact, mask or block personal data | `strategy="redact" \| "mask" \| "block"` |
| `ToolCallLimitMiddleware` / `ModelCallLimitMiddleware` | Cap calls for cost and loop control | Limits |
| `LLMToolSelectorMiddleware` | Pre-select relevant tools | Large tool sets |
| `TodoListMiddleware` | Persistent todo tool | Multi-step tasks |

```python
import os
AGENT_MODEL = "openai:" + os.getenv("OPENAI_MODEL", "gpt-6-luna")

agent = create_agent(model=AGENT_MODEL, tools=[], middleware=[
    PIIMiddleware("email", strategy="redact"),
    PIIMiddleware("credit_card", strategy="mask"),
])
```

### Human-in-the-loop approval

```python
hitl_agent = create_agent(
    model=llm,
    tools=[send_notification],
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_notification": True})],
    checkpointer=InMemorySaver(),   # required: the pause must be saved to resume
)
cfg = {"configurable": {"thread_id": "hitl-demo"}}
paused = hitl_agent.invoke({"messages": [("user", "Notify the manager.")]}, cfg, version="v2")
if paused.interrupts:
    resumed = hitl_agent.invoke(
        Command(resume={"decisions": [{"type": "approve"}]}), cfg, version="v2"
    )
```

- The agent pauses **before** the gated tool; with `version="v2"` the interrupt is on `result.interrupts`.
- Resume with the **same thread id**, or there is no saved state to continue.
- Decisions can approve, edit or reject.

```mermaid
sequenceDiagram
    participant U as Reviewer
    participant A as create_agent
    participant C as Checkpointer
    participant T as Gated tool
    U->>A: invoke(question, thread_id)
    A->>A: Model proposes gated tool call
    A->>C: Save paused state
    A-->>U: interrupts (approve / edit / reject)
    U->>A: Command(resume=decision), same thread_id
    A->>C: Load paused state
    alt approved or edited
        A->>T: Execute tool
        T-->>A: Result
    else rejected
        A->>A: Skip tool, explain
    end
    A-->>U: Final answer
```

### Summarization

`SummarizationMiddleware(model=llm, trigger=("messages", 8), keep=("messages", 4))` summarizes older messages once history exceeds 8 messages and keeps the 4 most recent verbatim. Trade-off: fewer tokens vs losing older details. This is the modern form of summary memory from [LangChain Building Blocks §5](../02-LangChain-Basics/LANGCHAIN-BUILDING-BLOCKS-AND-MEMORY.md#5-memory-types).

## 9. Agent architectures compared

| Architecture | How it works | Best for |
|--------------|--------------|----------|
| ReAct (prompt-based) | Model writes Thought/Action text; harness parses | Learning fundamentals |
| Tool-calling loop | Model emits structured tool calls | Default for modern models |
| Plan-and-execute | Planner writes steps first; executor follows | Long, predictable tasks |
| Conversational | Tool calling + memory | Multi-turn assistants |
| Structured-output | Loop ends in a validated schema | Feeding software |
| Deep agent | Tool calling + planning + filesystem + subagents | Long, open-ended work |
| Supervisor / multi-agent | Coordinator routes to specialists | Separable domains |

## 10. Deep Agents

`deepagents` keeps the same loop and adds:

1. **Planning** — a `write_todos` tool to break work into steps and track progress.
2. **Virtual filesystem** — `write_file`, `read_file`, `ls` keep intermediate results out of the main context.
3. **Subagents** — a `task` tool delegates subtasks to worker agents with isolated context.
4. **Context management** — summarization and offloading.

**Start with `create_agent`**: simpler, cheaper, easier to debug. Use deep agents for long, open-ended work; use LangGraph directly for custom control flow.

## 11. CrewAI vs LangGraph

| | CrewAI | LangGraph |
|--|--------|-----------|
| Abstraction | Roles, tasks, crews, flows | State graph: nodes, edges, reducers |
| Control | High-level, quick multi-agent setup | Fine-grained control of state and loops |
| Orchestration | Flows: `@start`, `@listen`, `@router` | Conditional edges, `Command`, `Send` |
| Best for | Role-based collaboration and pipelines | Custom agent loops, HITL, complex state |

`create_agent` itself runs on the LangGraph runtime, which is why checkpointers and interrupts work with it.

## Practice

- [ ] Write two tools; implement the manual loop with a step limit; replace it with `create_agent`.
- [ ] Replace the `eval` calculator with the AST-based one.
- [ ] Add memory and test two `thread_id`s; stream steps.
- [ ] Add `response_format` and read `structured_response`.
- [ ] Add HITL middleware: pause, approve, resume on the same thread.
- [ ] Add summarization, tool retry and PII redaction.

**Next:** [Important Questions §16–17](../IMPORTANT-QUESTIONS.md#16-langchain-10-runnables-retrieval--agents-cross-repo)
