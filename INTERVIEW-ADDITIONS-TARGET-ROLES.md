# Interview Additions — Target Roles (LangGraph, MCP, Production, Behavioral)

> Fills gaps called out in review. Use with [IMPORTANT-QUESTIONS.md](IMPORTANT-QUESTIONS.md).  
> Tag key: **Must** / **Good** / **Skip**

---

## Top 40 (start here)

Must-priority topics for target roles:
1–8 LangGraph depth · 9–12 MCP/A2A · 13–16 Project story & behavioral · 17–20 LLM fundamentals · 21–24 Evaluation · 25–28 Security · 29–32 Production · 33–36 RAG hybrid/eval · 37–40 Agent design

---

## A. LangGraph Depth (Must)

1. How does `interrupt()` work and how do you resume with `Command(resume=...)`?
2. When do you use `Command(update, goto)` vs a normal edge?
3. What is `Send` and how does it enable map-reduce?
4. How do parallel nodes + reducers work? Give a custom reducer example.
5. Why a durable checkpointer (SQLite/Postgres) instead of in-memory?
6. Name streaming modes and when to use `messages` vs `updates`.
7. Subgraph via `.invoke()` vs attach as a node — trade-off?
8. How do you prevent infinite agent loops?

## B. MCP and A2A (Must)

9. What is MCP and why use it instead of hard-coding tools?
10. Describe MCP client/server flow (tools listed, called, results returned).
11. What is A2A and how does it differ from MCP?
12. When would you expose a support-triage capability as an MCP tool?

## C. Project Story & Behavioral (Must)

13. Walk me through a project you built end to end.
14. Why move from support to AI / agentic systems?
15. What would you do differently if you rebuilt it?
16. How did you evaluate it, and what was the hardest bug?

## D. LLM Fundamentals (Must)

17. What is attention / a transformer at a high level?
18. What is a context window and what happens near the limit?
19. What is the KV cache and why does it matter for latency?
20. Why do models hallucinate?

## E. Evaluation (Must)

21. What is a golden set and how big should a first one be?
22. Offline vs online evaluation?
23. What is LLM-as-judge bias and how do you reduce it?
24. Which metrics for retrieval vs generation?

## F. Security (Must)

25. What is indirect prompt injection?
26. How do you apply least-privilege to tools?
27. Where do guardrails sit (input, tool, output)?
28. How do you avoid leaking secrets in logs or prompts?

## G. Production (Must)

29. How would you stream tokens from FastAPI (SSE)?
30. What belongs in Docker / docker-compose for a RAG agent?
31. How do you set latency and cost budgets?
32. Why pgvector (or similar) in the same Postgres as app data?

---

## Legacy note
Questions about `SimpleSequentialChain`, `ConversationBufferMemory`, and older `create_retrieval_chain` patterns are **legacy**. Prefer LangChain 1.x / `create_agent` and LangGraph answers in interviews.

## Off-target (Skip unless asked)
Fine-tuning deep dives, voice agents, Telegram bots, DataFrame agents — appendix material, not core for the target stack.
