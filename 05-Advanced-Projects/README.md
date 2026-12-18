# 05 - Advanced Projects

Apply what you have learned in complete systems.

## Projects to explore
- **CrewAI multi-agent systems** — agents with roles, tasks, and tools
- **Chat with SQL** — natural language interface to a database
- **Search engines / tool agents**
- **MathsGPT-style specialized apps**

Pick at least one and extend it.

## New: Voice Agents & Local LLM Serving
**[VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md](VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md)** — adapted from the `full-stack-ai-with-python` reference (`voice_agent`, `ollama_fastapi`, `todo_app`):
- Voice pipeline: microphone → STT (`speech_recognition`) → LLM → TTS (`gpt-4o-mini-tts`, streamed playback)
- Voice agent with tools (CoT tool loop + spoken OUTPUT)
- Serving a local Ollama model behind a FastAPI `/chat` endpoint
- Note on the plain front-end todo apps as UI practice

**Important questions:** [IMPORTANT-QUESTIONS.md → Voice & Serving](../IMPORTANT-QUESTIONS.md#6-voice-agents--full-stack-serving)

## Tips
- Start from the working examples in the original materials.
- Add error handling, better prompts, or a simple UI.
- Trace runs with LangSmith.
