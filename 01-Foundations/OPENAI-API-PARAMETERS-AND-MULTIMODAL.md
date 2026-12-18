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

load_dotenv()
client = OpenAI()

response = client.chat.completions.create(
    model="gpt-4o-mini",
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
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "What is Python?"}],
    temperature=0.6,
    max_tokens=25,     # output may be cut off mid-sentence
    n=3,               # three candidate answers
)
for choice in response.choices:
    print("-", choice.message.content)
print(response.choices[0].finish_reason)   # "stop" or "length" (hit max_tokens)
```

**Gotchas**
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
first = client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=tools)
msg = first.choices[0].message

if msg.tool_calls:
    messages.append(msg)
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)          # use json.loads, never eval()
        result = get_current_weather(**args)
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    second = client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=tools)
    print(second.choices[0].message.content)
else:
    print(msg.content)
```

> **Reference gotcha:** the notebook parses arguments with `eval(...)`. `eval` executes arbitrary code — always use `json.loads`. Also, the function result appended in the reference is just the location string, not the weather data; send back the actual function output.

See also the from-scratch agent loop in [COT-TOOL-AGENT.md](../04-Agents-and-LangGraph/COT-TOOL-AGENT.md).

---

## 5. Audio — Whisper Transcription & Translation

The reference `Audio-transilation` app (Flask) takes an uploaded audio file and a target language:
1. **Whisper translation** converts the audio into **English** text (`translate` always outputs English; `transcribe` keeps the original language).
2. A chat model translates that English text into the chosen target language.

```python
from openai import OpenAI
client = OpenAI()

# Speech -> English text
with open("recording.mp3", "rb") as audio_file:
    transcript = client.audio.translations.create(model="whisper-1", file=audio_file)

# English text -> target language
target_language = "Hindi"
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": f"You will be given a sentence in English; translate it into {target_language}."},
        {"role": "user", "content": transcript.text},
    ],
    temperature=0,
    max_tokens=256,
)
print(response.choices[0].message.content)
```

For speech-to-text in the original language use `client.audio.transcriptions.create(model="whisper-1", file=...)`. Newer transcription/TTS models also exist; for text-to-speech see [Voice Agents](../05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md).

**Gotchas:** the reference Flask app saves the upload under its own filename but always reads `static/Recording.mp3` — use the saved path. Validate file type/size for uploads.

---

## 6. Image Generation

The reference `DALLE-demo` (Flask) exposes `/generateimages/<prompt>` and requests several images.

```python
response = client.images.generate(
    model="gpt-image-1",     # DALL·E models are being retired; check current availability
    prompt="A cozy library inside a treehouse, watercolor style",
    n=1,
    size="1024x1024",
)
```

Image models return URLs or base64 data depending on the model. Watch content policies, cost per image, and size options. Always check the provider docs for currently available image models.

---

## Practice Checklist
- [ ] Call chat completions with different `temperature`, `max_tokens`, and `n`; inspect `finish_reason`.
- [ ] Implement modern tool calling with a weather function using `json.loads`.
- [ ] Translate an audio clip to English with Whisper, then to another language with a chat model.
- [ ] Generate an image from a prompt.

## Important Questions
See [IMPORTANT-QUESTIONS.md → Foundations](../IMPORTANT-QUESTIONS.md#1-foundations-tokenization-llm-apis-multimodal).

**Back to:** [01-Foundations](README.md)
