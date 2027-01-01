"""
Starter 04 - Telegram chatbot with per-chat history (aiogram 3.x).

Adapted from generative-ai-mastery/Materials/OpenAI/Telegram-chatbot.
Fixes applied: the reference stores only the last assistant reply in one global object
shared by all chats. Here history is kept per chat.id and /clear resets only that chat.
Uses the current OpenAI SDK (reference pins openai==0.28) and aiogram 3.x routers.

Usage:
    pip install aiogram openai python-dotenv
    cp .env.example .env   # add OPENAI_API_KEY and TELEGRAM_BOT_TOKEN
    python 04_telegram_bot_per_chat.py
"""
from __future__ import annotations

import asyncio
import logging
import os
from collections import defaultdict

from aiogram import Bot, Dispatcher, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import Message
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")  # override in .env

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not TELEGRAM_BOT_TOKEN:
    raise SystemExit("TELEGRAM_BOT_TOKEN is not set")

client = AsyncOpenAI()  # reads OPENAI_API_KEY from the environment
router = Router()

SYSTEM = {"role": "system", "content": "You are a helpful assistant."}
MAX_TURNS = 10  # keep the last N user+assistant pairs per chat

# In-memory state keyed by chat id. Use Redis/DB for production or multiple processes.
history_by_chat: dict[int, list[dict]] = defaultdict(list)


def trim(history: list[dict]) -> list[dict]:
    return history[-2 * MAX_TURNS :]


@router.message(CommandStart())
async def start(message: Message) -> None:
    await message.answer("Hi! I am a Telegram assistant. Send me a message. Use /help for commands.")


@router.message(Command("help"))
async def help_cmd(message: Message) -> None:
    await message.answer("/start - start\n/clear - clear THIS chat's history\n/help - show this menu")


@router.message(Command("clear"))
async def clear(message: Message) -> None:
    history_by_chat.pop(message.chat.id, None)
    await message.answer("Cleared this chat's conversation history.")


@router.message()
async def chat(message: Message) -> None:
    if not message.text:
        return
    history = history_by_chat[message.chat.id]
    history.append({"role": "user", "content": message.text})

    try:
        response = await client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[SYSTEM] + trim(history),
        )
        reply = response.choices[0].message.content or ""
    except Exception:
        logging.exception("LLM call failed")
        history.pop()  # don't keep an unanswered user turn
        await message.answer("Sorry, I couldn't process that right now.")
        return

    history.append({"role": "assistant", "content": reply})
    history_by_chat[message.chat.id] = trim(history)
    await message.answer(reply)


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    bot = Bot(token=TELEGRAM_BOT_TOKEN)
    dp = Dispatcher()
    dp.include_router(router)
    await dp.start_polling(bot)  # long polling; use webhooks in production


if __name__ == "__main__":
    asyncio.run(main())
