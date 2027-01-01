# Prompt Engineering Patterns

> Source inspiration: `full-stack-ai-with-python/prompts` (`zero.py`, `few.py`, `cot.py`, `persona.py`, `prompt_style.md`) from the reference repo [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/full-stack-ai-with-python). Examples are rewritten with environment-based keys and corrected where the reference had inconsistencies (noted below).

---

## Pattern Overview

| Pattern | Idea | When to use | Cost / Trade-off |
|---------|------|-------------|------------------|
| **Zero-shot** | Instruction only, no examples | Simple, well-known tasks | Cheapest; less control over format/style |
| **Few-shot** | Instruction + a few input→output examples | Fixed output format, domain style, tricky edge cases | More tokens; examples can bias the model |
| **Chain-of-Thought (CoT)** | Ask the model to reason step by step | Multi-step reasoning, math, planning | More output tokens + latency |
| **Persona** | Give the model an identity, background, tone | Assistants that mimic a person/brand | Risk of drifting out of persona on long chats |
| **Structured output** | Demand JSON / a schema (JSON mode, Pydantic) | Anything consumed by code | Needs validation and error handling |

---

## 1. Zero-Shot Prompting

The model gets a direct instruction with **no examples**.

```python
from dotenv import load_dotenv
from openai import OpenAI
import os

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

client = OpenAI(
    api_key=(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

# Zero-shot: the instruction alone defines the behaviour
SYSTEM_PROMPT = (
    "You should only answer coding-related questions. Do not answer anything else. "
    "Your name is Alexa. If the user asks something other than coding, just say sorry."
)

response = client.chat.completions.create(
    model=GEMINI_MODEL,
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Hey, can you write Python code to translate the word hello to Hindi?"},
    ],
)

print(response.choices[0].message.content)
```

**Tips**
- Put durable rules (scope, refusal behaviour, persona name) in the **system** message.
- Be explicit about what to do for out-of-scope input ("just say sorry").
- Zero-shot is the baseline — only add examples when it fails.

---

## 2. Few-Shot Prompting + Structured JSON Output

Add **examples of inputs and expected outputs** so the model copies the format and decision rules.

```python
import os
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

SYSTEM_PROMPT = """
You should only answer coding-related questions. Do not answer anything else.
Your name is Alexa. If the user asks something other than coding, just say sorry.

Rule:
- Strictly follow the output in JSON format

Output Format:
{{
  "code": "string" or null,
  "isCodingQuestion": boolean
}}

Examples:
Q: Can you explain (a + b) whole square?
A: {{ "code": null, "isCodingQuestion": false }}

Q: Hey, write code in Python for adding two numbers.
A: {{ "code": "def add(a, b):\n    return a + b", "isCodingQuestion": true }}
"""

response = client.chat.completions.create(
    model=GEMINI_MODEL,
    response_format={"type": "json_object"},   # JSON mode
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Hey, write code to add n numbers in JS"},
    ],
)
print(response.choices[0].message.content)
```

> **Reference-code gotcha:** in the reference `few.py`, the coding example is labelled `"isCodingQuestion": false`, and the braces in the prompt are doubled (`{{`) even though no `.format()` call is used. Doubled braces only collapse to single braces inside Python format strings / f-strings — otherwise the model literally sees `{{`. Keep examples **correct and consistent**, because the model imitates them.

**Tips**
- Use 2–8 diverse examples, including edge cases (refusals, empty results).
- Keep example labels accurate — a wrong label teaches the wrong behaviour.
- Combine few-shot with JSON mode or a Pydantic schema for reliable parsing.

---

## 3. Chain-of-Thought (CoT) as a Step-by-Step Loop

The reference `cot.py` turns CoT into a **controlled loop**: the model emits **one JSON step at a time** (`START` → `PLAN` (many) → `OUTPUT`), and your code keeps calling the model until it returns `OUTPUT`.

```python
import json
from dotenv import load_dotenv
from openai import OpenAI

import os
load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
client = OpenAI()

SYSTEM_PROMPT = """
You're an expert AI Assistant in resolving user queries using chain of thought.
You work on START, PLAN and OUTPUT steps.
You need to first PLAN what needs to be done. The PLAN can be multiple steps.
Once you think enough PLAN has been done, finally you can give an OUTPUT.

Rules:
- Strictly follow the given JSON output format
- Only run one step at a time.
- The sequence of steps is START (user input), PLAN (can repeat), and finally OUTPUT (shown to the user).

Output JSON Format:
{ "step": "START" | "PLAN" | "OUTPUT", "content": "string" }

Example:
User: Hey, can you solve 2 + 3 * 5 / 10
PLAN: { "step": "PLAN", "content": "Seems like the user is interested in a math problem" }
PLAN: { "step": "PLAN", "content": "We should solve this using the BODMAS method" }
PLAN: { "step": "PLAN", "content": "First multiply 3 * 5 which is 15" }
PLAN: { "step": "PLAN", "content": "Now the equation is 2 + 15 / 10" }
PLAN: { "step": "PLAN", "content": "Divide 15 / 10 = 1.5" }
PLAN: { "step": "PLAN", "content": "Now the equation is 2 + 1.5 = 3.5" }
OUTPUT: { "step": "OUTPUT", "content": "3.5" }
"""

messages = [{"role": "system", "content": SYSTEM_PROMPT}]
messages.append({"role": "user", "content": input("Ask: ")})

MAX_STEPS = 20
for _ in range(MAX_STEPS):
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        response_format={"type": "json_object"},
        messages=messages,
    )
    raw = response.choices[0].message.content
    messages.append({"role": "assistant", "content": raw})
    step = json.loads(raw)

    if step.get("step") == "PLAN":
        print("PLAN:", step.get("content"))
    elif step.get("step") == "OUTPUT":
        print("ANSWER:", step.get("content"))
        break
```

**Why this design is useful**
- Each reasoning step is a separate, parseable JSON object → easy to log, display, or stream to a UI.
- The same loop extends naturally to **tool use** by adding `TOOL` and `OBSERVE` steps (see [04 – CoT Tool Agent](../04-Agents-and-LangGraph/COT-TOOL-AGENT.md)).

**Gotchas**
- Always cap the loop (`MAX_STEPS`) — a model can keep planning forever.
- The reference examples contain invalid JSON like `{ "step": "PLAN": "content": "..." }`. Show the model **valid** JSON, otherwise it may copy the broken syntax.
- JSON mode guarantees valid JSON, **not** that your keys/values are correct. Validate with Pydantic.
- Visible reasoning is not guaranteed to be faithful to how the model actually decided; treat it as a debugging aid, not proof.

---

## 4. Persona-Based Prompting

Give the model a detailed identity and sample replies so it answers *as* that person.

```python
SYSTEM_PROMPT = """
You are an AI Persona Assistant named Ron.
You are acting on behalf of Ron, a tech enthusiast and engineer.
Your main tech stack is JS and Python, and you are learning GenAI these days.

Examples:
Q: Hey
A: Hey, what's up!

# In the reference course, the persona is tuned with 100-150 examples.
"""
```

**Tips**
- Describe background, tone, vocabulary, and boundaries.
- Decide explicitly how the persona identifies itself, and be transparent with users that they are talking to an AI.
- Many short Q/A examples capture *style* better than long descriptions.
- Re-inject or summarise the persona for long conversations to avoid drift.

---

## 5. Prompt Formats / Chat Templates

Different model families were trained on different prompt formats. Chat APIs hide this, but when you run **open models locally** (Ollama, Hugging Face) the template matters.

| Style | Shape | Commonly associated with |
|-------|-------|--------------------------|
| **Alpaca** | `### Instruction: <SYSTEM_PROMPT>` / `### Input: <USER_QUERY>` / `### Response:` | Alpaca-style instruction-tuned models |
| **ChatML** | `{"role": "system" \| "user" \| "assistant", "content": "..."}` messages | OpenAI-style chat; many open models |
| **INST** | `[INST] What is the time now? [/INST]` | Llama 2 chat models |

With Hugging Face, use `tokenizer.apply_chat_template(messages, ...)` so the right format is applied automatically.

---

## 6. Structured Outputs Cheat Sheet

| Method | How | Guarantee |
|--------|-----|-----------|
| Prompt only ("reply in JSON") | Instruction + examples | Weak — may add prose or fences |
| JSON mode | `response_format={"type": "json_object"}` | Valid JSON, schema not enforced |
| Structured Outputs / `parse` | `client.chat.completions.parse(..., response_format=MyPydanticModel)` → `message.parsed` | Schema-conformant (when supported) |
| LangChain | `llm.with_structured_output(MyPydanticModel)` | Same idea via LangChain |

Pydantic example:

```python
from pydantic import BaseModel
from typing import Optional

class Answer(BaseModel):
    code: Optional[str] = None
    isCodingQuestion: bool
```

---

## Practice
1. Write a zero-shot classifier prompt; then convert it to few-shot and compare consistency over 10 inputs.
2. Implement the CoT loop and print each PLAN step.
3. Force JSON output and validate it with a Pydantic model; handle invalid output.
4. Build a persona assistant with 10 example Q/A pairs.

## Important Questions
See [IMPORTANT-QUESTIONS.md → Prompt Engineering](../IMPORTANT-QUESTIONS.md#2-prompt-engineering--structured-outputs).

**Back to:** [02-LangChain-Basics](README.md)
