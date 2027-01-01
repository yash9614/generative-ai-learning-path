"""
Starter 03 - Chainlit chatbot with PER-SESSION history (task-oriented OrderBot).

Adapted from generative-ai-mastery/Materials/LLM-Apps-with-Chainlit-main.
Fix applied: the reference keeps one module-level `messages` list shared by every user.
Here each chat session gets its own history via cl.user_session.

Usage:
    pip install chainlit openai python-dotenv
    cp .env.example .env   # add OPENAI_API_KEY
    chainlit run 03_chainlit_session_chatbot.py
"""
from __future__ import annotations

import os
import chainlit as cl
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")  # override in .env
client = AsyncOpenAI()  # async client: one slow call doesn't block other sessions

SYSTEM_INSTRUCTION = """
You are OrderBot, an automated service to collect orders for a restaurant.
1. Greet the customer, then collect the order.
2. Ask if it is pickup or delivery.
3. Summarize the order and check if the customer wants to add anything else.
4. If delivery, ask for an address.
5. Show the total and confirm before payment.
Clarify options, extras and sizes. Respond in a short, friendly, conversational style.

Menu:
- Cheese Pizza (12 inch) - $9.99
- Pepperoni Pizza (12 inch) - $10.99
- Veggie Pizza (12 inch) - $10.99
- Spaghetti and Meatballs - $10.99
- Butter Chicken with Naan - $11.99
- Water Bottle - $1.00
- Coke - $1.50
"""

MAX_HISTORY_MESSAGES = 30  # keep system prompt + recent turns within budget


def trim(messages: list[dict]) -> list[dict]:
    if len(messages) <= MAX_HISTORY_MESSAGES + 1:
        return messages
    return [messages[0]] + messages[-MAX_HISTORY_MESSAGES:]


@cl.on_chat_start
async def on_chat_start():
    # Runs once per session -> isolated history per user/session
    cl.user_session.set("messages", [{"role": "system", "content": SYSTEM_INSTRUCTION}])
    await cl.Message(content="Hi! I'm OrderBot. What would you like to order today?").send()


@cl.on_message
async def on_message(message: cl.Message):
    messages = cl.user_session.get("messages") or [{"role": "system", "content": SYSTEM_INSTRUCTION}]
    messages.append({"role": "user", "content": message.content})

    try:
        response = await client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=trim(messages),
            temperature=0,  # consistent, factual order taking
            reasoning_effort="none",
        )
        reply = response.choices[0].message.content or ""
    except Exception as exc:
        reply = f"Sorry, something went wrong: {exc}"
    else:
        messages.append({"role": "assistant", "content": reply})
        cl.user_session.set("messages", trim(messages))

    await cl.Message(content=reply).send()
