# LangGraph Workflows: State, Conditional Edges & Checkpointing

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

load_dotenv()

llm = init_chat_model(model="gpt-4.1-mini", model_provider="openai")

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

small_llm = init_chat_model("gpt-4.1-mini", model_provider="openai")
big_llm = init_chat_model("gpt-4.1", model_provider="openai")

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

llm = init_chat_model(model="gpt-4.1-mini", model_provider="openai")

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
