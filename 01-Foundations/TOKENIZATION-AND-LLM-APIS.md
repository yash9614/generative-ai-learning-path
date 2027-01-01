# Tokenization & Your First LLM API Calls

> Source inspiration: `full-stack-ai-with-python/01_tokenization`, `hello_world`, and `image` from the reference repo [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/full-stack-ai-with-python). Code below is rewritten with environment-based keys — never hardcode API keys.

---

## 1. Tokenization — How Text Becomes Numbers

LLMs do not read characters or words directly. A **tokenizer** splits text into **tokens** (sub-word pieces) and maps each token to an integer ID from the model's vocabulary. The model then works with these IDs.

### Hands-on with `tiktoken` (OpenAI's tokenizer)

```bash
uv add tiktoken   # or: pip install tiktoken
```

```python
import tiktoken

enc = tiktoken.get_encoding("o200k_base")

text = "Hey There! My name is Ron"
tokens = enc.encode(text)
print("Tokens", tokens)          # e.g. [25216, 3274, 0, ...]

decoded = enc.decode(tokens)
print("Decoded", decoded)        # Hey There! My name is Ron
```

**What to observe**
- One word can become several tokens (`" Piyush"` may split into pieces), and a leading space is often part of the token.
- Punctuation (`!`) is usually its own token.
- `decode(encode(text))` gives back the original text — tokenization is lossless for normal text.
- Different model families use different encodings (`tiktoken` picks the right one via `encoding_for_model`; Hugging Face models ship their own tokenizer via `AutoTokenizer`).

### Why tokenization matters in practice

| Concern | Why |
|---------|-----|
| **Cost** | APIs bill per token (input + output). |
| **Context window** | Limits are in tokens, not characters or words. |
| **Chunking in RAG** | Chunk size should be measured in tokens for embedding/LLM limits. |
| **Truncation bugs** | Cutting text by characters can cut mid-token or exceed limits unexpectedly. |
| **Non-English text** | Many languages and code/emoji use more tokens per character than English. |
| **Counting** | `len(enc.encode(text))` gives the token count. |

**Rule of thumb (English):** ~1 token ≈ 4 characters ≈ 0.75 words. Always measure instead of guessing.

---

## 2. First LLM Call — OpenAI SDK

```bash
uv add openai python-dotenv
```

`.env`
```
OPENAI_API_KEY=your_key_here
```

```python
from dotenv import load_dotenv
from openai import OpenAI

import os
load_dotenv()                 # reads OPENAI_API_KEY from .env

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
client = OpenAI()

response = client.chat.completions.create(
    model=OPENAI_MODEL,
    messages=[
        {"role": "user", "content": "Hey, I am Ron! Nice to meet you"}
    ],
)

print(response.choices[0].message.content)
```

### Message roles
| Role | Purpose |
|------|---------|
| `system` | Sets behaviour, persona, rules, output format (highest-priority instruction). |
| `user` | The human's input. |
| `assistant` | Previous model replies — include them to give the model conversation history. |
| `developer` | Used in some newer OpenAI models for app-level instructions; the reference agent code uses it to feed **tool observations** back to the model. |

---

## 3. Same SDK, Different Provider — Gemini via the OpenAI-compatible Endpoint

Google Gemini exposes an **OpenAI-compatible** endpoint, so you can keep the OpenAI SDK and only change `api_key`, `base_url`, and `model`.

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

response = client.chat.completions.create(
    model=GEMINI_MODEL,
    messages=[
        {"role": "system", "content": "You are an expert in Maths and only answer maths-related questions. If the query is not related to maths, just say sorry."},
        {"role": "user", "content": "Hey, can you help me solve (a + b) whole square?"},
    ],
)

print(response.choices[0].message.content)
```

### Native Gemini SDK (`google-genai`)

```python
import os
from google import genai

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

client = genai.Client(api_key=(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")))

response = client.models.generate_content(
    model=GEMINI_MODEL,
    contents="Explain how AI works in a few words",
)
print(response.text)
```

**Takeaway:** OpenAI-compatible APIs (Gemini, Ollama, Groq, and others) let you swap providers with minimal code changes. Watch for feature gaps — not every provider supports every parameter (structured outputs, tools, logprobs).

---

## 4. Multimodal Input — Sending an Image

Vision-capable chat models accept a **list of content parts** instead of a plain string: text parts plus `image_url` parts (a public URL or a base64 data URL).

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
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Generate a caption for this image in about 50 words"},
                {"type": "image_url", "image_url": {"url": "https://images.pexels.com/photos/879109/pexels-photo-879109.jpeg"}},
            ],
        }
    ],
)

print("Response:", response.choices[0].message.content)
```

See also Hugging Face pipelines for local multimodal models in [06-Fine-tuning-HuggingFace](../06-Fine-tuning-HuggingFace/README.md).

---

## Practice Checklist
- [ ] Tokenize 5 sentences (English, Hindi, code, emoji) and compare token counts.
- [ ] Make your first OpenAI call, then repeat it against Gemini through the compatible endpoint.
- [ ] Add a system prompt that restricts the assistant to one domain and test off-topic questions.
- [ ] Send an image + question and ask for a structured caption.

## Important Questions
See [IMPORTANT-QUESTIONS.md → Foundations](../IMPORTANT-QUESTIONS.md#1-foundations-tokenization-llm-apis-multimodal).

**Next:** [02-LangChain-Basics](../02-LangChain-Basics/README.md)
