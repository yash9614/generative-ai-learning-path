# LangChain Building Blocks: Models, Prompts, Chains, Agents & Memory Types

> Source inspiration: `generative-ai-mastery/Materials/LangChain_Complete_Notebook.ipynb`, `LangChain_with_Hugging_Face.ipynb`, and `open llm/Code/Llama_2_LangChain.ipynb` from the reference repo [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/generative-ai-mastery/Materials). The notebooks use older LangChain APIs (`LLMChain`, `SimpleSequentialChain`, `ConversationChain`, `initialize_agent`), many of which are deprecated in current LangChain. This guide explains the **concepts** and shows the **modern LCEL equivalents**.

---

## 1. Models: LLMs vs Chat Models

| | LLM (text completion) | Chat model |
|--|--|--|
| Input | A string | A list of messages |
| Output | A string | An `AIMessage` |
| Examples in reference | `OpenAI(temperature=0.9)`, `HuggingFaceHub(repo_id="google/flan-t5-large")` | `ChatOpenAI`, `init_chat_model` |

```python
from langchain.chat_models import init_chat_model
import os

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

llm = init_chat_model(OPENAI_MODEL, model_provider="openai", temperature=0.9, reasoning_effort="none")
print(llm.invoke("What would be a good company name for a company that makes colorful socks?").content)
```

**Temperature** controls randomness: `0` → safest, most deterministic; `~0.7–1` → more creative but more likely to be wrong. Use low temperature for factual tasks, higher for idea generation.

`HuggingFaceHub` in the reference calls **hosted** HF models; `HuggingFacePipeline` runs them **locally** — see [Running Open Models](../06-Fine-tuning-HuggingFace/OPEN-MODELS-LOCAL-AND-QUANTIZED.md).

---

## 2. Prompt Templates

In apps you rarely send raw user input to the model; you insert it into a **prompt template**.

```python
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate

prompt = PromptTemplate.from_template(
    "I want to open a restaurant for {cuisine} food. Suggest a fancy name for it."
)
print(prompt.format(cuisine="Indian"))

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a naming expert."),
    ("human", "Suggest a fancy name for a {cuisine} restaurant."),
])
```

---

## 3. Chains: LCEL Replaces LLMChain

The reference builds `LLMChain(llm=llm, prompt=prompt)` and calls `chain.run(...)`. Today, compose with **LCEL** (`|`):

```python
chain = prompt | llm
print(chain.invoke({"cuisine": "Mexican"}).content)
```

### Sequential chains — output of one step feeds the next

Reference idea: generate a restaurant name, then suggest menu items for that name.

| Reference class | Behaviour |
|-----------------|-----------|
| `SimpleSequentialChain` | Passes a single output to the next chain; **returns only the final output** |
| `SequentialChain` | Named `output_key`s; can **return intermediate outputs** too |

Modern LCEL:

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

name_prompt = PromptTemplate.from_template(
    "Suggest a fancy name for a {cuisine} restaurant. Reply with only the name."
)
menu_prompt = PromptTemplate.from_template("Suggest some menu items for {restaurant_name}.")

name_chain = name_prompt | llm | StrOutputParser()
menu_chain = menu_prompt | llm | StrOutputParser()

# Keep both the intermediate name and the final menu (like SequentialChain)
full_chain = RunnablePassthrough.assign(restaurant_name=name_chain).assign(
    menu_items=lambda x: menu_chain.invoke({"restaurant_name": x["restaurant_name"]})
)
print(full_chain.invoke({"cuisine": "Indian"}))
# {'cuisine': 'Indian', 'restaurant_name': '...', 'menu_items': '...'}
```

Sequential chains are the **prompt-chaining** workflow pattern: split a task into steps where each step's output becomes the next step's input.

---

## 4. Agents and Tools (LangChain view)

From the reference: *agents involve an LLM deciding which action to take, taking it, seeing an observation, and repeating until done.*

- **Tool**: a function that performs a specific job (search, database lookup, Python REPL, another chain).
- **LLM**: the reasoning engine.
- **Agent**: the loop that lets the LLM choose and use tools.

The reference uses `initialize_agent(..., agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION)` with `wikipedia` and `llm-math` tools. Modern LangChain:

```python
from langchain.agents import create_agent   # API names vary by LangChain version
import os

AGENT_MODEL = "openai:" + os.getenv("OPENAI_MODEL", "gpt-6-luna")

agent = create_agent(model=AGENT_MODEL, tools=[...])
agent.invoke({"messages": [{"role": "user", "content": "What was the GDP of the US in 2024?"}]})
```

Why tools? A model can't know live or post-training facts (e.g. flight options, today's GDP figures); tools fetch them. See [04-Agents-and-LangGraph](../04-Agents-and-LangGraph/README.md).

---

## 5. Memory Types

By default a chain has **no memory** — each call is independent. The reference demonstrates:

| Memory (legacy class) | Keeps | Pros | Cons |
|-----------------------|-------|------|------|
| `ConversationBufferMemory` | The entire conversation | Full context | Grows without bound → cost, latency, context overflow |
| `ConversationBufferWindowMemory(k=3)` | Only the last *k* interactions | Bounded size | Forgets older facts |
| `ConversationChain` | A ready-made chat chain with buffer memory | Quick demo | Legacy |

Other common strategies (know these for interviews):
- **Summary memory**: summarize older turns and keep the summary + recent turns.
- **Summary buffer**: keep recent turns verbatim until a token limit, summarize the rest.
- **Token-limited trimming**: drop oldest messages beyond a token budget.
- **Entity memory**: track facts about entities mentioned.
- **External long-term memory**: retrieve relevant stored facts (e.g. mem0) — see [MEMORY-AGENT-MEM0.md](../04-Agents-and-LangGraph/MEMORY-AGENT-MEM0.md).

### Modern approach: message history per session

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import trim_messages
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])
chain = prompt | llm

store = {}
def get_history(session_id: str):
    return store.setdefault(session_id, InMemoryChatMessageHistory())

chat = RunnableWithMessageHistory(
    chain, get_history, input_messages_key="input", history_messages_key="history"
)
cfg = {"configurable": {"session_id": "ron"}}
chat.invoke({"input": "Who won the first cricket world cup?"}, config=cfg)
chat.invoke({"input": "Who was the captain of the winning team?"}, config=cfg)

# Window-like behaviour: trim history to a token budget before sending
trimmed = trim_messages(store["ron"].messages, max_tokens=500, token_counter=llm, strategy="last")
```

In LangGraph, memory across turns is handled by **checkpointers** keyed by `thread_id` — see [LANGGRAPH-WORKFLOWS-CHECKPOINTING.md](../04-Agents-and-LangGraph/LANGGRAPH-WORKFLOWS-CHECKPOINTING.md).

---

## 6. Document Loaders (bridge to RAG)

The reference ends with `PyPDFLoader("my_paper.pdf").load()`, returning one `Document` per page with `metadata` (`source`, `page`). Loaders + splitters + embeddings + vector stores are the start of the RAG pipeline in [03-RAG-Systems](../03-RAG-Systems/README.md).

---

## Practice
1. Build a prompt template and run it with LCEL.
2. Recreate the restaurant-name → menu sequential chain and return both outputs.
3. Implement a chat with per-session history, then add trimming and compare behaviour with a full buffer.

## Important Questions
See [IMPORTANT-QUESTIONS.md → LangChain & Memory](../IMPORTANT-QUESTIONS.md#9-langchain-building-blocks-chains--memory-types).

**Back to:** [02-LangChain-Basics](README.md)
