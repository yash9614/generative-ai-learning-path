# OpenAI API Parameters & Multimodal APIs (Audio, Images)

> Source inspiration: `generative-ai-mastery/Materials/OpenAI` (`Openai-demo/openaidemo1.ipynb`, `openaidemo2.ipynb`, `Audio-transilation`, `DALLE-demo`) from the reference repo [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/generative-ai-mastery/Materials). The reference uses the legacy `openai` 0.x style (`openai.ChatCompletion.create`); examples here use the current SDK (`client.chat.completions.create`). Keys come from `.env`.

---

## 1. Chat Completions vs (Legacy) Completions

| | Chat Completions | Completions (legacy) |
|--|--|--|
| Input | List of `messages` with roles (`system`, `user`, `assistant`) | A single `prompt` string |
| Best for | Assistants, multi-turn conversations, instruction following | Older base models / text continuation |
| Today | The standard interface | Largely deprecated; chat models expect messages |

```python
from dotenv import load_dotenv
from openai import OpenAI

import os
load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
client = OpenAI()

response = client.chat.completions.create(
    model=OPENAI_MODEL,
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello, how are you?"},
    ],
)
print(response.choices[0].message.content)
```

### Multi-turn context in one request
The model is stateless. To let it "remember", send earlier turns as messages:

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello, how are you?"},
    {"role": "user", "content": "I am 25 years old and I am a programmer."},
    {"role": "user", "content": "Tell me about me."},
]
```
(Normally you alternate `user` and `assistant` messages, appending each reply.)

---

## 2. Key Generation Parameters

| Parameter | What it does | Typical use |
|-----------|--------------|-------------|
| `temperature` | Randomness of sampling. Low (0–0.3) = focused/deterministic; high (0.7–1+) = more varied/creative | 0 for classification, extraction, factual Q&A; higher for brainstorming |
| `top_p` | Nucleus sampling: sample from the smallest set of tokens whose probability sums to `p` | Alternative to temperature — change one, not both |
| `max_tokens` / `max_completion_tokens` | Caps the length of the generated output | Control cost/latency; too low truncates answers |
| `n` | Number of completions to generate for the prompt | Generate several candidates |
| `stop` | Stop sequences that end generation | Structured formats |
| `logprobs` / `top_logprobs` | Return token log-probabilities | Confidence estimates, classification scores |
| `response_format` | JSON mode / structured outputs | Machine-readable output |

```python
import os
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

response = client.chat.completions.create(
    model=OPENAI_MODEL,
    messages=[{"role": "user", "content": "What is Python?"}],
    temperature=0.6,
    max_completion_tokens=25,     # output may be cut off mid-sentence
    n=3,               # three candidate answers
    reasoning_effort="none",
)
for choice in response.choices:
    print("-", choice.message.content)
print(response.choices[0].finish_reason)   # "stop" or "length" (hit the token limit)
```

**Gotchas**
- `gpt-6-luna` reasons by default. Set `reasoning_effort="none"` when you use `temperature` or `top_p`, or when calling tools through Chat Completions; otherwise remove those sampling parameters. For reasoning together with tools, use the Responses API.
- `temperature=0` is *mostly* deterministic but not guaranteed identical across runs/infrastructure.
- If `finish_reason == "length"`, the answer was truncated by the token limit.
- Output tokens are billed too — set sensible limits.

---

## 3. One Model, Many NLP Tasks (via prompting)

The reference demo uses the same chat call for several classic NLP tasks — only the instruction changes:

| Task | Example prompt |
|------|----------------|
| Sentiment | `Give me the sentiment of this sentence: This Movie is Amazing!` |
| Translation | `Give me the Hindi translation of this sentence: This Movie is Amazing!` |
| Language detection | `Detect the language of this sentence: ...` |
| Code generation | `Give me Python code to add 2 numbers` |

For production, add output constraints (e.g. "reply with only Positive/Negative/Neutral" or a JSON schema) so results are easy to parse.

---

## 4. Function Calling (legacy `functions` → modern `tools`)

The reference `openaidemo2.ipynb` shows the classic function-calling flow with a weather function:

```
1. Describe functions (name, description, JSON-schema parameters)
2. Send messages + functions → model may return a function_call {name, arguments}
3. Your code executes the function
4. Append the assistant's function_call message and a {role: "function"} result message
5. Call the model again → final natural-language answer
```

Modern equivalent with `tools` (supports parallel calls):

```python
import json
import os

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

def get_current_weather(location: str):
    # In production this would call a real weather API (keep its key in .env)
    return json.dumps({"location": location, "temperature": "31 C", "condition": "sunny"})

tools = [{
    "type": "function",
    "function": {
        "name": "get_current_weather",
        "description": "Get the current weather in a given location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "The city and state, e.g. San Francisco, CA"},
            },
            "required": ["location"],
        },
    },
}]

messages = [{"role": "user", "content": "What is the temperature of Bangalore?"}]
first = client.chat.completions.create(model=OPENAI_MODEL, messages=messages, tools=tools, reasoning_effort="none")
msg = first.choices[0].message

if msg.tool_calls:
    messages.append(msg)
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)          # use json.loads, never eval()
        result = get_current_weather(**args)
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    second = client.chat.completions.create(model=OPENAI_MODEL, messages=messages, tools=tools, reasoning_effort="none")
    print(second.choices[0].message.content)
else:
    print(msg.content)
```

> **Reference gotcha:** the notebook parses arguments with `eval(...)`. `eval` executes arbitrary code — always use `json.loads`. Also, the function result appended in the reference is just the location string, not the weather data; send back the actual function output.

See also the from-scratch agent loop in [COT-TOOL-AGENT.md](../04-Agents-and-LangGraph/COT-TOOL-AGENT.md).

For the API OpenAI recommends for new projects, continue with [OpenAI Responses API vs Chat Completions](OPENAI-RESPONSES-API-VS-CHAT-COMPLETIONS.md).

---

## 5. Audio — Whisper Transcription & Translation

The historical reference `Audio-transilation` app (Flask) takes an uploaded audio file and a target language. It used `whisper-1` to translate audio into English, then used a chat model to translate that text into the chosen language. Whisper's translation endpoint and `whisper-1` are deprecated (shutdown February 26, 2027). Now transcribe the recording in its original language and let a chat model translate the text directly.

```python
from openai import OpenAI
import os

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
client = OpenAI()

# Speech -> text in the original language
with open("recording.mp3", "rb") as audio_file:
    transcript = client.audio.transcriptions.create(model="gpt-transcribe", file=audio_file)

# Transcript -> target language
target_language = "Hindi"
response = client.chat.completions.create(
    model=OPENAI_MODEL,
    messages=[
        {"role": "system", "content": f"Translate the given text into {target_language}."},
        {"role": "user", "content": transcript.text},
    ],
    temperature=0,
    max_completion_tokens=256,
    reasoning_effort="none",
)
print(response.choices[0].message.content)
```

For live translation during a conversation, OpenAI offers the Realtime translation API with `gpt-realtime-translate`. For text-to-speech see [Voice Agents](../05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md).

**Gotchas:** the reference Flask app saves the upload under its own filename but always reads `static/Recording.mp3` — use the saved path. Validate file type/size for uploads.

---

## 6. Image Generation

The reference `DALLE-demo` (Flask) exposes `/generateimages/<prompt>` and requests several images.

```python
import base64
import os

response = client.images.generate(
    model=os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2.6-flare"),
    prompt="A cozy library inside a treehouse, watercolor style",
    n=1,
    size="1024x1024",
)
assert response.data and response.data[0].b64_json
with open("library.png", "wb") as f:
    f.write(base64.b64decode(response.data[0].b64_json))
```

GPT Image models return base64-encoded image data. Watch content policies, cost per image, and size options. Always check the provider docs for currently available image models.

---

## Practice Checklist
- [ ] Call chat completions with different `temperature`, `max_tokens`, and `n`; inspect `finish_reason`.
- [ ] Implement modern tool calling with a weather function using `json.loads`.
- [ ] Transcribe an audio clip, then translate the text into another language with a chat model.
- [ ] Generate an image from a prompt.

## Important Questions
See [IMPORTANT-QUESTIONS.md → Foundations](../IMPORTANT-QUESTIONS.md#1-foundations-tokenization-llm-apis-multimodal).

**Back to:** [01-Foundations](README.md)
