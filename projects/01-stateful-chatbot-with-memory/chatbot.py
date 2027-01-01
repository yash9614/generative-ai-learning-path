"""Must-do project 1: stateful chatbot with memory, as a script.

Keeps a separate message list for each session_id and trims old turns.
The notebook version is 02-LangChain-Basics/chatbots-with-memory.ipynb.

Modes (LLM_PROVIDER):
  offline (default)  deterministic fake replies, no API key.
  groq / openai      real chat model, using GROQ_MODEL or OPENAI_MODEL.

Usage:
  uv run --extra core python projects/01-stateful-chatbot-with-memory/chatbot.py
"""
from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

load_dotenv()

SYSTEM = "You are a concise study assistant. Use the conversation so far."


class SessionMemory:
    def __init__(self, max_messages: int = 6):
        self.max_messages = max_messages
        self.sessions: dict[str, list] = {}

    def history(self, session_id: str) -> list:
        return self.sessions.setdefault(session_id, [])

    def add(self, session_id: str, user: str, reply: str) -> None:
        history = self.history(session_id)
        history.extend([HumanMessage(content=user), AIMessage(content=reply)])
        if len(history) > self.max_messages:
            del history[: len(history) - self.max_messages]


def offline_reply(history: list, user: str) -> str:
    earlier = [m.content for m in history if isinstance(m, HumanMessage)]
    if "what did i" in user.lower() or "remember" in user.lower():
        return "Earlier you said: " + (" | ".join(earlier) if earlier else "nothing yet")
    return f"Noted ({len(earlier) + 1} user message(s) in this session): {user}"


def model_reply(provider: str, history: list, user: str) -> str:
    from langchain.chat_models import init_chat_model
    if provider == "groq":
        llm = init_chat_model(os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), model_provider="groq")
    else:
        llm = init_chat_model(os.getenv("OPENAI_MODEL", "gpt-6-luna"), model_provider="openai", reasoning_effort="none")
    reply = llm.invoke([SystemMessage(content=SYSTEM), *history, HumanMessage(content=user)])
    return str(reply.content)


def chat(memory: SessionMemory, provider: str, session_id: str, user: str) -> str:
    history = list(memory.history(session_id))
    reply = offline_reply(history, user) if provider == "offline" else model_reply(provider, history, user)
    memory.add(session_id, user, reply)
    return reply


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["offline", "groq", "openai"], default=os.getenv("LLM_PROVIDER", "offline"))
    args = parser.parse_args()
    memory = SessionMemory(max_messages=6)
    turns = [
        ("alex", "My name is Alex and I am studying RAG."),
        ("sam", "My name is Sam."),
        ("alex", "What did I say earlier?"),
        ("sam", "What did I say earlier?"),
    ]
    print(f"Provider: {args.provider}")
    for session_id, user in turns:
        reply = chat(memory, args.provider, session_id, user)
        print(f"[{session_id}] You: {user}")
        print(f"[{session_id}] Bot: {reply}")
    print(f"Stored messages: alex={len(memory.history('alex'))}, sam={len(memory.history('sam'))}")


if __name__ == "__main__":
    main()
