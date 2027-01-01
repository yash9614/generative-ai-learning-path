# LangGraph Workflows: State, Conditional Edges & Checkpointing

> **Canonical source:** this repo is the introduction to LangGraph. For deeper LangGraph work (durable checkpoints, human-in-the-loop patterns and agent workflows), use [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path). The notes here stay as the in-repo introduction.

## Safe by default

For optional project 9: apply these checks when extending the guide.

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

> Source inspiration: `full-stack-ai-with-python/langraph_learn` (`chat.py`, `chat_2.py`, `chat_checkpoint.py`, `docker-compose.yml`) from the reference repo [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/full-stack-ai-with-python).

---

## Core Vocabulary

| Term | Meaning |
|------|---------|
| **State** | A shared data structure (often a `TypedDict`) passed from node to node. |
| **Node** | A Python function: receives state, returns an update to state. |
| **Edge** | Fixed transition from one node to another. |
| **Conditional edge** | A routing function that inspects state and returns the name of the next node. |
| **START / END** | Virtual entry and exit points. |
| **Reducer** | Function that decides how updates merge into state (e.g. `add_messages` appends instead of overwriting). |
| **Checkpointer** | Saves state snapshots per `thread_id` so conversations persist across invocations/restarts. |

```bash
uv add langgraph langchain langchain-openai python-dotenv
```

---

## 1. Linear Graph with a Message Reducer (`chat.py`)

```
(START) ──► chatbot ──► samplenode ──► (END)
```

```python
from dotenv import load_dotenv
from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain.chat_models import init_chat_model

import os
load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

llm = init_chat_model(model=OPENAI_MODEL, model_provider="openai")

class State(TypedDict):
    messages: Annotated[list, add_messages]

def chatbot(state: State):
    response = llm.invoke(state.get("messages"))
    return {"messages": [response]}            # appended to history by add_messages

def samplenode(state: State):
    print("Inside samplenode:", state)
    return {"messages": ["Sample Message Appended"]}

graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("samplenode", samplenode)

graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", "samplenode")
graph_builder.add_edge("samplenode", END)

graph = graph_builder.compile()

updated_state = graph.invoke({"messages": ["Hi! What is LangGraph?"]})
print(updated_state)
```

**How state flows**
```
state = { messages: ["Hi! What is LangGraph?"] }
chatbot(state)  -> returns ["LangGraph is ..."]
state = { messages: ["Hi! What is LangGraph?", "LangGraph is ..."] }   # add_messages appended
samplenode(state) -> returns ["Sample Message Appended"]
state = { messages: [..., "Sample Message Appended"] }
```

Without the `add_messages` reducer, returning `{"messages": [response]}` would **replace** the list instead of appending to it.

---

## 2. Conditional Edges — Routing / Fallback (`chat_2.py`)

```
(START) ──► chatbot ──► evaluate_response ──┬──► endnode ──► (END)
                                           └──► chatbot_gemini ──► endnode ──► (END)
```

```python
from typing_extensions import TypedDict
from typing import Optional, Literal
from langgraph.graph import StateGraph, START, END
from langchain.chat_models import init_chat_model
import os

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
OPENAI_LARGE_MODEL = os.getenv("OPENAI_LARGE_MODEL", "gpt-6.2-sol")

small_llm = init_chat_model(OPENAI_MODEL, model_provider="openai", reasoning_effort="none")
big_llm = init_chat_model(OPENAI_LARGE_MODEL, model_provider="openai", use_responses_api=True)

class State(TypedDict):
    user_query: str
    llm_output: Optional[str]
    is_good: Optional[bool]

def chatbot(state: State):
    state["llm_output"] = small_llm.invoke(state["user_query"]).content
    return state

def evaluate_response(state: State) -> Literal["chatbot_gemini", "endnode"]:
    # Real version: ask an LLM judge / rule to set state["is_good"]
    if state.get("is_good"):
        return "endnode"
    return "chatbot_gemini"          # fallback to a stronger model

def chatbot_gemini(state: State):
    state["llm_output"] = big_llm.invoke(state["user_query"]).content
    return state

def endnode(state: State):
    return state

builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_node("chatbot_gemini", chatbot_gemini)
builder.add_node("endnode", endnode)

builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", evaluate_response)
builder.add_edge("chatbot_gemini", "endnode")
builder.add_edge("endnode", END)

graph = builder.compile()
print(graph.invoke({"user_query": "Hey, what is 2 + 2?"}))
```

**Notes**
- The routing function returns a **node name**; annotate it with `Literal[...]` so the graph (and visualizer) knows the possible branches.
- In the reference, the evaluator is a placeholder (`if False:`), so it *always* falls back. Replace it with a real check (LLM-as-judge, schema validation, confidence rule).
- Despite the node name `chatbot_gemini`, the reference calls the same OpenAI client with a bigger model — the pattern is **cheap model first → evaluate → stronger model fallback** (model routing).
- Prefer returning a partial update (`return {"llm_output": ...}`) over mutating and returning the whole `state`.

---

## 3. Checkpointing with MongoDB (`chat_checkpoint.py`)

Without a checkpointer, every `invoke` starts fresh. A **checkpointer** stores the graph state after each step, keyed by `thread_id`, so the next call with the same `thread_id` continues the conversation.

```yaml
# docker-compose.yml (local MongoDB for development)
services:
  mongodb:
    image: mongo
    ports:
      - 27017:27017
    environment:
      MONGO_INITDB_ROOT_USERNAME: admin
      MONGO_INITDB_ROOT_PASSWORD: admin
    volumes:
      - mongodb_data:/data/db
volumes:
  mongodb_data:
```

```bash
docker compose up -d
uv add langgraph-checkpoint-mongodb
```

```python
import os
from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.mongodb import MongoDBSaver

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

llm = init_chat_model(model=OPENAI_MODEL, model_provider="openai")

class State(TypedDict):
    messages: Annotated[list, add_messages]

def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}

builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

DB_URI = os.getenv("MONGODB_URI", "mongodb://admin:admin@localhost:27017")

with MongoDBSaver.from_conn_string(DB_URI) as checkpointer:
    graph = builder.compile(checkpointer=checkpointer)

    config = {"configurable": {"thread_id": "user-ron"}}   # one thread per user/session

    while True:
        user_input = input("> ")
        for chunk in graph.stream({"messages": [user_input]}, config, stream_mode="values"):
            chunk["messages"][-1].pretty_print()
```

Try: *"My name is Ron"* → then *"What is my name?"* in the same `thread_id` — the model remembers. Change the `thread_id` and it forgets.

**Checkpointing essentials**
- `thread_id` isolates conversations (per user, per chat session).
- Other savers: `InMemorySaver` (tests), `SqliteSaver` (local), Postgres saver (production).
- Enables: multi-turn memory, **human-in-the-loop** pauses/resume, fault tolerance (resume after crash), time travel / debugging.
- Checkpoints store short-term (thread) memory; long-term memory across threads uses a **store** or a memory layer like mem0 (see [MEMORY-AGENT-MEM0.md](MEMORY-AGENT-MEM0.md)).
- Production: secure DB credentials via environment variables, never commit them.

---

## Practice
1. Build the linear graph and print state after each node.
2. Add a real evaluator node and route between two models.
3. Add MongoDB checkpointing and verify memory per `thread_id`.
4. Visualize the graph: `print(graph.get_graph().draw_mermaid())`.

## Important Questions
See [IMPORTANT-QUESTIONS.md → LangGraph](../IMPORTANT-QUESTIONS.md#4-agents--langgraph).

**Back to:** [04-Agents-and-LangGraph](README.md)
---

## 4. Parallel Fan-out and Reducers

When two nodes run in the same step and write the **same** state key, LangGraph needs a **reducer** to merge the writes. Without one, concurrent updates to a key raise an error. `Annotated[list[str], operator.add]` concatenates lists from parallel branches.

```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    question: str
    findings: Annotated[list[str], operator.add]   # reducer: concatenate lists from parallel branches
    answer: str

def docs_search(state: State):
    return {"findings": [f"docs: result for {state['question']}"]}

def faq_search(state: State):
    return {"findings": [f"faq: result for {state['question']}"]}

def combine(state: State):
    return {"answer": " | ".join(state["findings"])}

g = StateGraph(State)
g.add_node("docs_search", docs_search)
g.add_node("faq_search", faq_search)
g.add_node("combine", combine)
g.add_edge(START, "docs_search")      # fan-out: both branches start together
g.add_edge(START, "faq_search")
g.add_edge("docs_search", "combine")  # fan-in: combine waits for both
g.add_edge("faq_search", "combine")
g.add_edge("combine", END)
app = g.compile()
out = app.invoke({"question": "refund policy", "findings": []})
print(out["answer"])
assert len(out["findings"]) == 2
```

Output: `docs: result for refund policy | faq: result for refund policy`

```mermaid
flowchart LR
    S([START]) --> D[docs_search]
    S --> F[faq_search]
    D -->|findings| C[combine<br/>reducer: operator.add]
    F -->|findings| C
    C --> E([END])
```

## 5. Human-in-the-Loop with `interrupt()` and `Command(resume=...)`

`interrupt(value)` pauses the graph inside a node and returns `value` to the caller under `__interrupt__`. The caller resumes the **same thread** with `Command(resume=...)`, and the value becomes the return value of `interrupt()`. Interrupts require a **checkpointer**, because the paused state must be saved.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

class State(TypedDict):
    draft: str
    decision: str

def write_draft(state: State):
    return {"draft": "Refund of 499 approved."}

def human_review(state: State):
    # Pauses the graph and surfaces the draft to the caller.
    decision = interrupt({"question": "Approve this draft?", "draft": state["draft"]})
    return {"decision": decision}

def send(state: State):
    return {"draft": state["draft"] + f" [decision={state['decision']}]"}

g = StateGraph(State)
g.add_node("write_draft", write_draft)
g.add_node("human_review", human_review)
g.add_node("send", send)
g.add_edge(START, "write_draft")
g.add_edge("write_draft", "human_review")
g.add_edge("human_review", "send")
g.add_edge("send", END)
app = g.compile(checkpointer=InMemorySaver())   # interrupts need a checkpointer

config = {"configurable": {"thread_id": "review-1"}}
first = app.invoke({"draft": "", "decision": ""}, config)
print("paused:", first["__interrupt__"][0].value)
final = app.invoke(Command(resume="approved"), config)   # resume the SAME thread
print("resumed:", final["draft"])
```

```mermaid
sequenceDiagram
    participant App
    participant G as Graph
    participant DB as Checkpointer
    App->>G: invoke(input, thread_id)
    G->>DB: save checkpoint
    G-->>App: __interrupt__ payload
    App->>App: human decides
    App->>G: Command(resume=decision), same thread_id
    G->>DB: load checkpoint
    G-->>App: final state
```

Gotchas:
- On resume, the node containing `interrupt()` **re-runs from its start**. Put side effects (sending email, charging) after the interrupt or in a separate node, and make them idempotent.
- Use the same `thread_id` to resume; a new thread starts a new run.

## 6. Subgraphs

A compiled graph can be added as a node of another graph. If parent and subgraph share state keys (here `topic` and `notes`), state flows through directly. If schemas differ, wrap the subgraph in a function that maps parent state → subgraph input and subgraph output → parent update.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class ResearchState(TypedDict):
    topic: str
    notes: str

def search(state: ResearchState):
    return {"notes": f"notes about {state['topic']}"}

research = StateGraph(ResearchState)
research.add_node("search", search)
research.add_edge(START, "search")
research.add_edge("search", END)
research_graph = research.compile()

class ParentState(TypedDict):
    topic: str
    notes: str
    report: str

def write_report(state: ParentState):
    return {"report": f"Report based on {state['notes']}"}

parent = StateGraph(ParentState)
parent.add_node("research", research_graph)   # compiled subgraph used as a node (shared keys: topic, notes)
parent.add_node("write_report", write_report)
parent.add_edge(START, "research")
parent.add_edge("research", "write_report")
parent.add_edge("write_report", END)
app = parent.compile()
print(app.invoke({"topic": "pgvector"})["report"])
```

Why use subgraphs: reuse a tested component (e.g. a retrieval subgraph) in several agents, keep each team's graph small, and isolate state.

## 7. `Command` and `Send` (Dynamic Routing and Map-Reduce)

- `Command(update=..., goto=...)` lets a node update state **and** choose the next node.
- `Send("node", payload)` launches a node with a custom payload. Returning a list of `Send` objects from a conditional edge creates a dynamic **map-reduce**: one worker per item, results merged by a reducer.

```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, Send

class State(TypedDict):
    topic: str
    sections: list[str]
    drafts: Annotated[list[str], operator.add]
    route: str

def plan(state: State):
    return {"sections": ["intro", "pricing", "faq"]}

def route_after_plan(state: State):
    # Command(goto=...) chooses the next node; Send fans out one worker per section
    return [Send("write_section", {"section": s}) for s in state["sections"]]

class SectionState(TypedDict):
    section: str

def write_section(state: SectionState):
    return {"drafts": [f"section<{state['section']}> written"]}

def publish(state: State):
    return {"route": f"published {len(state['drafts'])} sections"}

g = StateGraph(State)
g.add_node("plan", plan)
g.add_node("write_section", write_section)
g.add_node("publish", publish)
g.add_edge(START, "plan")
g.add_conditional_edges("plan", route_after_plan, ["write_section"])
g.add_edge("write_section", "publish")
g.add_edge("publish", END)
app = g.compile()
out = app.invoke({"topic": "product", "sections": [], "drafts": [], "route": ""})
print(sorted(out["drafts"]), "->", out["route"])

# Command can also update state and jump: return Command(update={...}, goto="publish")
```

```mermaid
flowchart LR
    P[plan] -->|Send section intro| W1[write_section]
    P -->|Send section pricing| W2[write_section]
    P -->|Send section faq| W3[write_section]
    W1 -->|drafts| PUB[publish<br/>reducer merges drafts]
    W2 -->|drafts| PUB
    W3 -->|drafts| PUB
```

## 8. SQLite and Postgres Checkpointers

| Checkpointer | Package | Use |
|--------------|---------|-----|
| `InMemorySaver` | `langgraph-checkpoint` | Tests, notebooks |
| `SqliteSaver` | `langgraph-checkpoint-sqlite` | Local apps, single process |
| `PostgresSaver` | `langgraph-checkpoint-postgres` | Production, multiple workers |
| MongoDB saver | `langgraph-checkpoint-mongodb` | Shown in §3 above |

SQLite (runs offline):

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver

class State(TypedDict):
    messages: Annotated[list, add_messages]

def echo(state: State):
    return {"messages": [{"role": "assistant", "content": "echo: " + state["messages"][-1].content}]}

g = StateGraph(State)
g.add_node("echo", echo)
g.add_edge(START, "echo")
g.add_edge("echo", END)

with SqliteSaver.from_conn_string("checkpoints.sqlite") as saver:   # file-backed, survives restarts
    app = g.compile(checkpointer=saver)
    config = {"configurable": {"thread_id": "user-42"}}
    app.invoke({"messages": [{"role": "user", "content": "hello"}]}, config)
    app.invoke({"messages": [{"role": "user", "content": "again"}]}, config)
    snapshot = app.get_state(config)
    print("messages in thread:", len(snapshot.values["messages"]))
    print("checkpoints:", len(list(app.get_state_history(config))))
```

Postgres (call `setup()` once to create the checkpoint tables):

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    messages: list

def reply(state: State):
    return {"messages": state["messages"] + ["ok"]}

graph = StateGraph(State)
graph.add_node("reply", reply)
graph.add_edge(START, "reply")
graph.add_edge("reply", END)

# pip install langgraph-checkpoint-postgres psycopg[binary]
from langgraph.checkpoint.postgres import PostgresSaver

DB_URI = "postgresql://postgres:postgres@localhost:5432/postgres"

with PostgresSaver.from_conn_string(DB_URI) as saver:
    saver.setup()                      # create checkpoint tables once
    app = graph.compile(checkpointer=saver)   # `graph` = your StateGraph builder
    config = {"configurable": {"thread_id": "user-42"}}
    app.invoke({"messages": [{"role": "user", "content": "hi"}]}, config)
    print("state:", app.get_state(config).values)
```

Async variants (`AsyncSqliteSaver`, `AsyncPostgresSaver`) exist for async servers. Always scope state by `thread_id`.

## 9. Streaming: Sync and Async Modes

| `stream_mode` | Yields | Use |
|---------------------|--------|-----|
| `"updates"` | Only the state changes from each node | Progress indicators, debugging |
| `"values"` | The full state after each step | Inspecting state evolution |
| `"messages"` | LLM tokens + metadata | Token-by-token chat UIs |
| `"custom"` | Data written by nodes via a stream writer | Custom progress events |
| `"debug"` | Detailed execution events | Deep debugging |

```python
import asyncio
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    text: str
    steps: int

def clean(state: State):
    return {"text": state["text"].strip().lower(), "steps": state["steps"] + 1}

def count(state: State):
    return {"text": f"{state['text']} ({len(state['text'].split())} words)", "steps": state["steps"] + 1}

g = StateGraph(State)
g.add_node("clean", clean)
g.add_node("count", count)
g.add_edge(START, "clean")
g.add_edge("clean", "count")
g.add_edge("count", END)
app = g.compile()
inp = {"text": "  Hello LangGraph  ", "steps": 0}

for update in app.stream(inp, stream_mode="updates"):   # only what each node changed
    print("updates:", update)
for value in app.stream(inp, stream_mode="values"):    # full state after each step
    print("values:", value)

async def main():
    async for update in app.astream(inp, stream_mode="updates"):   # async API for FastAPI / servers
        print("async:", update)

asyncio.run(main())
```

In FastAPI, use `async for chunk in app.astream(...)` and return a `StreamingResponse` (for example Server-Sent Events).

## 10. Feature Checklist

| Feature | Covered in |
|---------|-----------|
| State + reducers | §1, §4 |
| Conditional edges | §2 |
| Checkpointing (MongoDB, SQLite, Postgres) | §3, §8 |
| Parallel fan-out | §4 |
| Interrupts / HITL | §5 |
| Subgraphs | §6 |
| `Command` / `Send` | §7 |
| Streaming (sync + async) | §9 |

Interview answers: [INTERVIEW-ADDITIONS-TARGET-ROLES.md §A](../INTERVIEW-ADDITIONS-TARGET-ROLES.md#a-langgraph-depth-must) · [IMPORTANT-QUESTIONS.md §4 → LangGraph depth](../IMPORTANT-QUESTIONS.md#langgraph-depth).

