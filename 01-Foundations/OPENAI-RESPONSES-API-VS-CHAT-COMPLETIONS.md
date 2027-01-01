# OpenAI Responses API vs Chat Completions

> Builds on [OpenAI API Parameters & Multimodal](OPENAI-API-PARAMETERS-AND-MULTIMODAL.md). Checked against OpenAI's documentation in January 2027. The snippets need `uv sync --extra core` and `OPENAI_API_KEY`. Model IDs change; override `OPENAI_MODEL` as shown below.

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
client = OpenAI()
```

The remaining snippets in this guide reuse `client` and `OPENAI_MODEL` from this setup.

## 1. Which API to use now
OpenAI recommends the **Responses API** (`/v1/responses`) for all new projects. **Chat Completions** (`/v1/chat/completions`) is still supported, so existing integrations can move one flow at a time. The older Assistants API was shut down on August 26, 2026; OpenAI directs existing users to migrate to Responses. See [Migrate to the Responses API](https://developers.openai.com/api/docs/guides/migrate-to-responses).

Chat Completions is still reasonable for a stable existing feature, for portability across OpenAI-compatible providers, when you need several candidate answers from one request (`n`), or when you need an audio model that returns spoken output.

| Aspect | Chat Completions | Responses |
|--------|------------------|-----------|
| Input | `messages` | `input`: a string or a list of typed items |
| System guidance | `system` / `developer` message | `developer` message in `input`, or top-level `instructions` for one request |
| Output | `choices[0].message` | `output` list of items; `output_text` joins the output text |
| Output limit | `max_completion_tokens` | `max_output_tokens` |
| Reasoning effort | `reasoning_effort="low"` | `reasoning={"effort": "low"}` |
| Structured output | `response_format` with a nested `json_schema` | `text.format`, with the schema fields directly inside it |
| Function definition | Nested under `"function"` | Flat: `{"type": "function", "name": ..., "parameters": ...}` |
| Function result | `tool` message with `tool_call_id` | `function_call_output` item with `call_id` |
| State | Your app resends the history | Manual replay, `previous_response_id`, or Conversations API |
| Storage default | Depends on the project's logging setting | Stored by default |
| Streaming | Chunks with `delta` | Typed events such as `response.output_text.delta` and `response.completed` |
| Tools | Function calling; web search only with search models | Function calling plus hosted tools |

An **item** is a message, a reasoning item, a function call, or a hosted tool call. The first entry in `response.output` is not necessarily the answer, so iterate by `item.type` when you need more than the final text.

For `gpt-6-luna`, OpenAI recommends Responses for built-in tools and function calling. Chat Completions supports function calling on this model only with `reasoning_effort="none"` ([GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna)).

## 2. Migration snippet

**Before (Chat Completions):**
```python
old = client.chat.completions.create(
    model=OPENAI_MODEL,
    messages=[
        {"role": "developer", "content": "Answer in two sentences."},
        {"role": "user", "content": "What is a vector index?"},
    ],
    temperature=0,
    reasoning_effort="none",
    max_completion_tokens=200,
)
print(old.choices[0].message.content)
```

**After (Responses):**
```python
new = client.responses.create(
    model=OPENAI_MODEL,
    instructions="Answer in two sentences.",
    input=[{"role": "user", "content": "What is a vector index?"}],
    reasoning={"effort": "none"},
    temperature=0,
    max_output_tokens=200,
)
if new.status == "completed":
    print(new.output_text)
else:
    print("Response status:", new.status, new.incomplete_details)
```

To let the model reason, raise `reasoning` to `{"effort": "low"}` or higher, remove `temperature`, and leave more room in `max_output_tokens`, because that limit includes reasoning tokens.

For streams, replace the `delta` handler:
```python
stream = client.responses.create(model=OPENAI_MODEL, input="Name three uses of embeddings.", stream=True)
for event in stream:
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
    elif event.type in ("error", "response.failed", "response.incomplete"):
        print("\nStream problem:", event.type)
print()
```

Migrate one flow at a time and compare answers, latency, token usage and errors before switching all traffic.

## 3. Built-in tools
Enable tools with the `tools` list. A single Responses request can run several hosted tool calls before returning an answer ([Using tools](https://developers.openai.com/api/docs/guides/tools)).

| Tool type | What it does |
|-----------|--------------|
| `web_search` | Searches the web and can return citations |
| `file_search` | Searches uploaded files stored in a vector store |
| `code_interpreter` | Runs code in a hosted container, useful for data analysis and charts |
| `image_generation` | Generates or edits images |
| `mcp` | Connects to a remote MCP server |
| `computer` | Proposes mouse and keyboard actions; your runtime or a hosted environment performs them and returns observations |
| Shell and `apply_patch` | Runs shell commands or applies file changes, depending on the configured environment |
| `function` | Calls your own code; you execute it and send back the result |

The same tools guide also lists skills, video understanding, tool search (loading only the tool definitions a task needs) and programmatic tool calling. Tool availability depends on the model and account, and hosted tools can add charges beyond tokens.

```python
answer = client.responses.create(
    model=OPENAI_MODEL,
    input="What is the latest stable Python release?",
    tools=[{"type": "web_search"}],
)
print(answer.output_text)
for item in answer.output:
    if item.type == "message":
        for part in item.content:
            if part.type == "output_text":
                for note in part.annotations:
                    if note.type == "url_citation":
                        print(note.title, note.url)
```

For a custom function, the loop below executes every call and returns each result with the matching `call_id`:
```python
import json

tools = [{
    "type": "function",
    "name": "days_to_hours",
    "description": "Convert a number of days to hours.",
    "parameters": {
        "type": "object",
        "properties": {"days": {"type": "integer"}},
        "required": ["days"],
        "additionalProperties": False,
    },
    "strict": True,
}]
first = client.responses.create(model=OPENAI_MODEL, input="How many hours are in 3 days? Use the tool.", tools=tools)
results = []
for item in first.output:
    if item.type == "function_call":
        if item.name != "days_to_hours":
            raise ValueError(f"Unknown tool: {item.name}")
        args = json.loads(item.arguments)
        results.append({
            "type": "function_call_output",
            "call_id": item.call_id,
            "output": str(args["days"] * 24),
        })
if results:
    first = client.responses.create(model=OPENAI_MODEL, previous_response_id=first.id, input=results, tools=tools)
print(first.output_text)
```
A real agent repeats this loop until there are no function calls, with a limit on the number of rounds. See [LLM security](../04-Agents-and-LangGraph/LLM-SECURITY-OWASP-AND-BROWSER-AGENTS.md) before giving a model tools that change data or browse the web.

## 4. Keeping conversation state
Choose one approach per conversation ([Conversation state](https://developers.openai.com/api/docs/guides/conversation-state)).

| Approach | How | Best for | Gotcha |
|----------|-----|----------|--------|
| Manual history | Store items yourself and resend them | Full control, trimming your own history, Zero Data Retention | Replay all output items, including reasoning items |
| `previous_response_id` | Pass the ID of the preceding response | Short chains and tool loops; you can branch by continuing from an earlier ID | The whole chain still counts toward the context window |
| Conversations API | Create a conversation once and pass `conversation=...` | Durable conversations across sessions, devices or background jobs | You must manage access to and deletion of the conversation |

```python
# Chain responses
r1 = client.responses.create(
    model=OPENAI_MODEL,
    instructions="You are a concise tutor.",
    input="My name is Asha and I am learning RAG.",
)
r2 = client.responses.create(
    model=OPENAI_MODEL,
    instructions="You are a concise tutor.",  # instructions are not carried over
    previous_response_id=r1.id,
    input="What is my name and what am I learning?",
)
print(r2.output_text)

# Durable conversation
conversation = client.conversations.create(metadata={"user": "demo-user"})
for question in ["Remember that my favourite language is Python.", "What is my favourite language?"]:
    turn = client.responses.create(model=OPENAI_MODEL, conversation=conversation.id, input=question)
    print(turn.output_text)
client.conversations.delete(conversation.id)

# Stateless: keep history in your own application
history = [{"role": "user", "content": "Define chunking in one sentence."}]
s1 = client.responses.create(model=OPENAI_MODEL, input=history, store=False)
history += s1.output
history.append({"role": "user", "content": "Now give an example."})
s2 = client.responses.create(model=OPENAI_MODEL, input=history, store=False)
print(s2.output_text)
```

**Gotchas**
- Responses are stored for 30 days by default. Conversation objects and their items are not removed by that 30-day limit. Set `store=False` when the provider should not retain responses; Zero Data Retention organizations enforce this automatically.
- Use either `previous_response_id` or `conversation` in a request, not both.
- A `developer` message in `input` remains in a chained history, but top-level `instructions` apply only to the current request.
- Sending only an ID reduces network traffic, but previous input tokens are still billed as input tokens and still count toward the context window. Trim old turns or use [compaction](https://developers.openai.com/api/docs/guides/compaction) for long conversations.
- Map stored IDs to the authenticated user on your server. Do not let a browser submit another user's response or conversation ID.

## 5. Structured Outputs
Use strict schemas when code will consume the result. In Python, `responses.parse` builds the schema from a Pydantic model and returns a parsed object ([Structured model outputs](https://developers.openai.com/api/docs/guides/structured-outputs)).

```python
from typing import Literal, Optional
from pydantic import BaseModel

class Ticket(BaseModel):
    topic: Literal["billing", "technical", "other"]
    urgent: bool
    order_id: Optional[str]

parsed = client.responses.parse(
    model=OPENAI_MODEL,
    input="I was charged twice and the payment is blocking my account. Please help now.",
    text_format=Ticket,
)
ticket = parsed.output_parsed
if ticket is None:
    print("No parsed result; check for a refusal or an incomplete response.", parsed.status)
else:
    print(ticket.topic, ticket.urgent, ticket.order_id)
```

Without the helper, pass a JSON Schema manually:
```python
raw = client.responses.create(
    model=OPENAI_MODEL,
    input="Classify this message: the invoice looks wrong.",
    text={"format": {
        "type": "json_schema",
        "name": "category",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"category": {"type": "string", "enum": ["billing", "technical", "other"]}},
            "required": ["category"],
            "additionalProperties": False,
        },
    }},
)
print(json.loads(raw.output_text) if raw.status == "completed" and raw.output_text else raw.status)
```

Strict objects list every property as required and set `additionalProperties` to `false`. For an optional value, allow `null`, as `Ticket.order_id` does. A valid schema does not guarantee that the values are true, and a refusal or a truncated response may contain no parsed object. For the comparison with JSON mode, see [Structured Outputs Cheat Sheet](../02-LangChain-Basics/PROMPT-ENGINEERING-PATTERNS.md#6-structured-outputs-cheat-sheet).

## Practice
1. Convert one Chat Completions example from this stage to Responses and compare the token usage.
2. Run the same three-turn conversation with all three state approaches.
3. Add a second custom tool to the loop and stop after five rounds.

## Important Questions
See [IMPORTANT-QUESTIONS.md → Foundations](../IMPORTANT-QUESTIONS.md#openai-responses-api).

**Back to:** [01-Foundations](README.md)
