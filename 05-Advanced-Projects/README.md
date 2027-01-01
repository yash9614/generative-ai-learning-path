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
- Voice pipeline: microphone → STT (`speech_recognition`) → LLM → TTS (`gpt-realtime-2.1-mini`, Realtime API)
- Voice agent with tools (CoT tool loop + spoken OUTPUT)
- Serving a local Ollama model behind a FastAPI `/chat` endpoint
- Note on the plain front-end todo apps as UI practice

**Important questions:** [IMPORTANT-QUESTIONS.md → Voice & Serving](../IMPORTANT-QUESTIONS.md#6-voice-agents--full-stack-serving)

## New: GenAI App Projects
**[GENAI-APP-PROJECTS.md](GENAI-APP-PROJECTS.md)** — adapted from the `generative-ai-mastery/Materials` reference (`Interview Question Creator`, `LLM-Apps-with-Chainlit-main`, `OpenAI/Telegram-chatbot`):
- Interview Question Creator: PDF → questions (refine chain) → answers (RetrievalQA over FAISS) → CSV, served with FastAPI
- Chainlit OrderBot: task-oriented system prompt and conversation flow
- Telegram chatbot with aiogram
- Choosing a UI: Streamlit, Chainlit, FastAPI, Flask, chat platforms
- Gotchas: shared global history across users, unsafe upload filenames

**Important questions:** [IMPORTANT-QUESTIONS.md → GenAI app projects](../IMPORTANT-QUESTIONS.md#11-genai-app-projects--deployment-patterns)

## Deep Dive (Iteration 2)
[GENAI-APP-PROJECTS.md → App Engineering Details](GENAI-APP-PROJECTS.md#5-deep-dive-app-engineering-details-iteration-2) — empty PDF pages and lost page metadata, append-mode duplicates, upload → analyze → download flow, safe upload handling with `UploadFile`, background jobs for long pipelines, Chainlit `@cl.on_chat_start` + `cl.user_session`, Telegram polling vs webhooks and per-chat state, Flask debug-mode risk.

## Tips
- Start from the working examples in the original materials.
- Add error handling, better prompts, or a simple UI.
- Trace runs with LangSmith.

## Iteration 3
- **[MATERIALS-PROJECT-DEEP-DIVE.md](MATERIALS-PROJECT-DEEP-DIVE.md)** — financial news files & metadata, OpenAI vs Gemini RAG, Flask upload/MIME/temp-file patterns, refine prompts & token budgeting, Telegram command/state lifecycle, hosted vs local HF pipelines.
- Starters: [02 FastAPI PDF → Q&A → CSV](../starter-templates/02_fastapi_pdf_qa_csv.py) · [03 Chainlit per-session chatbot](../starter-templates/03_chainlit_session_chatbot.py) · [04 Telegram per-chat bot](../starter-templates/04_telegram_bot_per_chat.py)
- [Chat app lifecycle diagram](../ARCHITECTURE-DIAGRAMS.md#5-chat-app-request-lifecycles)

## Latest GenAI Trends: Modern Inference & Serving (December 2026)
**[MODERN-INFERENCE-AND-SERVING.md](MODERN-INFERENCE-AND-SERVING.md)** — why serving engines matter (continuous batching, PagedAttention, prefix caching, RadixAttention), prefill vs decode, KV-cache memory and concurrency, prompt-cache cost math, disaggregated prefill/decode, speculative decoding (EAGLE, MTP, n-gram), constrained structured outputs with Groq / Hugging Face examples, engine selection and serving metrics.

**Important questions:** [Appendix: model-internals questions (was IMPORTANT-QUESTIONS.md §20)](../APPENDIX-MODEL-INTERNALS.md#modern-inference--serving)

## Review Additions: CrewAI & Deployment
- **[CREWAI-MULTI-AGENT.md](CREWAI-MULTI-AGENT.md)** — agents, tasks, crews, sequential/hierarchical processes, tools, flows, Groq LLM config.
- **[FASTAPI-DEPLOYMENT-DOCKER.md](FASTAPI-DEPLOYMENT-DOCKER.md)** — RAG API with FastAPI + pgvector, Dockerfile and docker-compose ([deployment/](deployment/)).

## EU AI Act Essentials for GenAI Engineers
**[EU-AI-ACT-ESSENTIALS-FOR-GENAI.md](EU-AI-ACT-ESSENTIALS-FOR-GENAI.md)** — risk tiers, GPAI obligations, application dates and a compliance checklist.  
**Important questions:** [IMPORTANT-QUESTIONS.md](../IMPORTANT-QUESTIONS.md#eu-ai-act-for-genai-engineers)
