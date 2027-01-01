# Voice Agents (STT → LLM → TTS) & Local LLM Serving (Ollama + FastAPI)

> Source inspiration: `full-stack-ai-with-python/voice_agent` (`main.py`, `cusor.py`) and `ollama_fastapi/server.py` from the reference repo [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/full-stack-ai-with-python).

## Safe by default

For optional projects 11, 12: apply these checks when extending the guide.

Reject client filenames that contain path components. Save uploads under a unique server-generated name, verify that the resolved path stays inside the upload directory, and enforce a size limit and an allowlist of extensions, content types and file signatures. Delete temporary files when the job finishes. The example below accepts PDFs; for text or audio, change the allowlist and check the matching signature or encoding.

```python
from pathlib import Path, PurePosixPath
from uuid import uuid4

ALLOWED = {".pdf": "application/pdf"}  # extend for other document types
MAX_BYTES = 5_000_000

def save_pdf(root: Path, filename: str, content_type: str, stream) -> Path:
    if not filename or any(c in filename for c in ("/", chr(92), chr(0))):
        raise ValueError("Invalid filename")
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix not in ALLOWED or content_type != ALLOWED[suffix]:
        raise ValueError("File type is not allowed")
    data = stream.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES:
        raise ValueError("File is empty or too large")
    if not data.startswith(b"%PDF-"):
        raise ValueError("File content is not a PDF")
    base = root.resolve()
    target = (base / f"{uuid4().hex}{suffix}").resolve()
    if target.parent != base:
        raise ValueError("Upload path escapes the upload directory")
    with target.open("xb") as handle:
        handle.write(data)
    return target
```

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

---

## Part A — Voice Agent Pipeline

```
🎙️ Microphone ──► Speech-to-Text (STT) ──► LLM (text reply) ──► Text-to-Speech (TTS) ──► 🔊 Speaker
                 speech_recognition          chat.completions        gpt-realtime-2.1-mini
                 + Google recognizer                                 (Realtime PCM)
```

### Basic voice assistant (`voice_agent/main.py`)

```bash
uv sync --extra core --extra voice
# Microphone access may need PyAudio (pip install pyaudio) and OS audio libraries.
```

```python
import asyncio
import base64
import os
import numpy as np
from dotenv import load_dotenv
import speech_recognition as sr
from openai import OpenAI, AsyncOpenAI
from openai.helpers import LocalAudioPlayer

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
client = OpenAI()
async_client = AsyncOpenAI()

async def tts(speech: str):
    # Generate speech with the Realtime API (the old Speech API models shut down on January 6, 2027).
    pcm = bytearray()
    async with async_client.realtime.connect(
        model=os.getenv("OPENAI_TTS_MODEL", "gpt-realtime-2.1-mini")
    ) as connection:
        await connection.response.create(response={
            "output_modalities": ["audio"],
            "audio": {"output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "coral"}},
            "instructions": "Read the supplied text aloud exactly as written, in a cheerful manner.",
            "input": [{"type": "message", "role": "user",
                       "content": [{"type": "input_text", "text": speech}]}],
        })
        while True:
            event = await connection.recv()
            if event.type == "response.output_audio.delta":
                pcm.extend(base64.b64decode(event.delta))
            elif event.type == "error":
                raise RuntimeError(event.error.message)
            elif event.type == "response.done":
                if event.response.status != "completed" or not pcm or len(pcm) % 2:
                    raise RuntimeError("The response did not produce complete audio.")
                break
    await LocalAudioPlayer().play(np.frombuffer(bytes(pcm), dtype=np.int16))

def main():
    r = sr.Recognizer()                      # Speech to Text

    with sr.Microphone() as source:          # Mic access
        r.adjust_for_ambient_noise(source)
        r.pause_threshold = 2                # seconds of silence = end of phrase

        system_prompt = """
        You're an expert voice agent. You are given the transcript of what the user
        has said using voice. Output as if you are a voice agent: whatever you write
        will be converted back to audio using AI and played back to the user.
        """
        messages = [{"role": "system", "content": system_prompt}]

        while True:
            print("Speak something...")
            audio = r.listen(source)

            print("Processing audio... (STT)")
            try:
                stt = r.recognize_google(audio)
            except sr.UnknownValueError:
                print("Sorry, I didn't catch that.")
                continue
            print("You said:", stt)

            messages.append({"role": "user", "content": stt})
            response = client.chat.completions.create(model=OPENAI_MODEL, messages=messages)
            reply = response.choices[0].message.content
            messages.append({"role": "assistant", "content": reply})

            print("AI response:", reply)
            asyncio.run(tts(speech=reply))

main()
```

### Voice agent **with tools** (`voice_agent/cusor.py`)
This file combines the [CoT tool-calling agent](../04-Agents-and-LangGraph/COT-TOOL-AGENT.md) with voice:
1. Listen on the microphone and transcribe with `recognize_google`.
2. Run the START → PLAN → TOOL → OBSERVE → OUTPUT loop with Pydantic structured output.
3. When the `OUTPUT` step arrives, speak `parsed_result.content` with `tts()`.

So the user can *say* "What's the weather in Delhi?", the agent calls `get_weather`, and *speaks* the answer.

### Voice-specific design tips
- **Prompt for speech:** tell the model to answer briefly, avoid markdown, lists, code blocks, URLs and emoji — they sound bad when spoken.
- **Latency matters:** stream STT, LLM tokens and TTS where possible; start speaking the first sentence early.
- **Keep history** (as above) so follow-up questions work.
- **Errors:** handle silence / unrecognized speech (`UnknownValueError`) and STT service errors.
- **Endpointing:** `pause_threshold` controls how long a pause ends the user's turn.
- **Privacy & cost:** audio may be sent to third-party STT/TTS services.
- Apply the same tool-safety rules as text agents (no unrestricted command execution).

### Architectures
| Approach | Description | Trade-off |
|----------|-------------|-----------|
| **Cascaded** (STT → LLM → TTS) | Three components, as in the reference | Easy to build/debug, choose best-of-breed parts; higher latency, loses tone/emotion |
| **Speech-to-speech (realtime)** | One multimodal model handles audio in/out over streaming connections | Lower latency, preserves expression; more complex, provider-specific |

---

## Part B — Serve a Local LLM with Ollama + FastAPI

Running models locally avoids per-token API costs and keeps data on your machine.

```bash
# Install Ollama from https://ollama.com, then:
ollama pull gemma:2b
ollama serve            # serves on http://localhost:11434
uv add fastapi uvicorn ollama
```

```python
# server.py
from fastapi import FastAPI, Body
from ollama import Client

app = FastAPI()
client = Client(host="http://localhost:11434")

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.post("/chat")
def chat(message: str = Body(..., description="The message")):
    response = client.chat(
        model="gemma:2b",
        messages=[{"role": "user", "content": message}],
    )
    return {"response": response.message.content}
```

```bash
uvicorn server:app --reload --port 8000
curl -X POST "http://localhost:8000/chat" -H "Content-Type: application/json" -d '"What is RAG?"'
```

**Lessons**
- FastAPI turns a model call into an HTTP API that any frontend (web, mobile) can call; `/docs` gives interactive Swagger docs.
- Ollama also exposes an **OpenAI-compatible** endpoint (`http://localhost:11434/v1`), so the OpenAI SDK can talk to local models.
- Local models are smaller/weaker than frontier hosted models — test quality for your task.
- For slow generations use streaming responses or the [queued pattern](../03-RAG-Systems/QDRANT-RAG-AND-ASYNC-QUEUE.md).
- Don't hardcode personal contact details in demo endpoints; keep config in environment variables.

---

## Note on `todo_app`
The reference `todo_app` (and the HTML/CSS/JS inside `voice_agent`) is a plain **front-end todo list** (add/delete tasks, toggle theme) with no AI code. It is useful as a UI exercise: a typical next step is to connect such a front end to an AI backend (FastAPI) — for example, "add a task by voice" or "let an agent manage my todos" through API calls.

---

## Practice
1. Build the basic voice assistant and tune `pause_threshold`.
2. Add the CoT tool loop so the voice agent can answer live-data questions.
3. Serve a local model through FastAPI and call it from `curl` or a small web page.

## Important Questions
See [IMPORTANT-QUESTIONS.md → Voice & Local Serving](../IMPORTANT-QUESTIONS.md#6-voice-agents--full-stack-serving).

**Back to:** [05-Advanced-Projects](README.md)
