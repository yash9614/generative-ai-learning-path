# Interview Additions — Target Roles (LangGraph, MCP, Production, Behavioral)

> Fills gaps called out in review. Use with [IMPORTANT-QUESTIONS.md](IMPORTANT-QUESTIONS.md).  
> Tag key: **Must** / **Good** / **Skip**

**Answers:** each of the 40 questions below is followed directly by a short, speakable answer (4–6 lines).

*Behavioral answer 14 includes support context (CSAT/SLA awareness); any metric in it must be your own measured result, labelled as such. Project-specific answers 13, 15, and 16 should be updated once Project 1 exists.*

---

## Top 40 (start here)

Must-priority topics for target roles:
1–8 LangGraph depth · 9–12 MCP/A2A · 13–16 Project story & behavioral · 17–20 LLM fundamentals · 21–24 Evaluation · 25–28 Security · 29–32 Production · 33–36 RAG hybrid/eval · 37–40 Agent design

---

## A. LangGraph Depth (Must)

**1. How does `interrupt()` work and how do you resume with `Command(resume=...)`?**  
`interrupt()` pauses the graph and returns control to the caller, storing the current state via the checkpointer. You later resume by invoking the graph with `Command(resume=value)`. On resume, the interrupted node **re-runs from its start**, and `interrupt()` then returns the resume value, so keep side effects before the interrupt idempotent or move them after it (or into a separate node). Resuming needs the same `thread_id` and a checkpointer. This is the standard pattern for human-in-the-loop approval.

**2. When do you use `Command(update, goto)` vs a normal edge?**  
Use a normal edge for fixed, predictable transitions. Use `Command(update=..., goto=...)` when a node needs to both update state and dynamically choose the next node (for example, after a tool call or a decision). It keeps routing logic inside the node instead of a separate conditional edge.

**3. What is `Send` and how does it enable map-reduce?**  
`Send` lets a node dynamically dispatch work to multiple instances of another node in parallel. Each `Send` carries its own input. After all parallel nodes finish, a reducer combines their outputs. This is the LangGraph way to implement map-reduce.

**4. How do parallel nodes + reducers work? Give a custom reducer example.**  
When multiple nodes write to the same state key in the same step (in parallel), a reducer decides how to combine the updates. Without a reducer, LangGraph raises `InvalidUpdateError` ("Can receive only one value per step"); overwriting (last value wins) only happens across sequential steps. A custom reducer (e.g. `operator.add` or a function that merges lists/dicts) appends or merges instead. Example: a reducer that concatenates lists of retrieved documents from parallel retrievers.

**5. Why a durable checkpointer (SQLite/Postgres) instead of in-memory?**  
In-memory checkpointers lose state on restart and do not work across processes. A durable checkpointer (SQLite or Postgres) lets you resume long-running or human-in-the-loop workflows after crashes, deployments, or from different workers. It is required for production HITL and multi-turn agents.

**6. Name streaming modes and when to use `messages` vs `updates`.**  
Common modes are `values`, `updates`, and `messages`. Use `messages` when you want to stream individual tokens or message chunks to the user (chat UI). Use `updates` when you want to see which nodes ran and what state they changed (debugging or progress UI).

**7. Subgraph via `.invoke()` vs attach as a node — trade-off?**  
Calling a subgraph with `.invoke()` gives you full control and isolates its state, but you handle the result manually. Attaching it as a node lets the parent graph manage it and share the checkpointer more easily. Use `.invoke()` when the subgraph is a black box; attach it when you want tighter integration and shared persistence.

**8. How do you prevent infinite agent loops?**  
Set a hard max iteration / recursion limit. Detect repeated identical tool calls. Add clear stopping conditions in the prompt or graph. Use timeouts. Log and alert when an agent approaches the limit.

## B. MCP and A2A (Must)

**9. What is MCP and why use it instead of hard-coding tools?**  
MCP (Model Context Protocol) is a standard way for agents to discover and call tools and resources. Instead of hard-coding tool schemas in every agent, you expose them once via an MCP server. Any MCP-compatible client can then use them. This reduces duplication and makes tools reusable across agents and applications.

**10. Describe MCP client/server flow (tools listed, called, results returned).**  
The client connects to the MCP server and calls `list_tools` to get available tools and their schemas. When the model decides to use a tool, the client sends a `call_tool` request with the tool name and arguments. The server executes the tool and returns the result. The client feeds the result back to the model as a tool observation.

**11. What is A2A and how does it differ from MCP?**  
MCP is for connecting an agent to tools and data. A2A (Agent-to-Agent) is for agents discovering and calling other agents. MCP is agent-to-tool; A2A is agent-to-agent. A2A typically involves Agent Cards that describe an agent’s capabilities and security requirements.

**12. When would you expose a support-triage capability as an MCP tool?**  
When multiple agents or applications need the same triage logic (for example, a chat agent, an email agent, and an internal dashboard). Exposing it as an MCP tool lets all of them call the same implementation instead of duplicating the classification and routing code.

## C. Project Story & Behavioral (Must)

**13. Walk me through a project you built end to end.**  
(Placeholder — fill after Project 1) I built a support-ticket triage agent. It loads historical tickets, classifies the issue type and priority with an LLM, retrieves relevant policy documents via RAG, and either auto-responds or escalates. I exposed it with FastAPI, containerized it with Docker, and evaluated it on a small golden set of past tickets.

**14. Why move from support to AI / agentic systems?**  
In support I handled high-volume inquiries and saw the same patterns around order issues, policy questions, and escalations. [Your measured result — optional: e.g. how you reduced escalations or improved a support metric, only if you measured it.] I want to build systems that handle the routine cases accurately so humans can focus on complex issues. My experience with CSAT, SLAs, and escalation management gives me a clear sense of what good triage, citations, and hand-offs look like for customers.

**15. What would you do differently if you rebuilt it?**  
(Placeholder) I would add hybrid retrieval and a reranker earlier, measure retrieval quality on a golden set before optimizing generation, and design the escalation path with explicit human-in-the-loop interrupts from the start.

**16. How did you evaluate it, and what was the hardest bug?**  
(Placeholder) I created a small golden set of tickets with expected categories and answers. The hardest bug was the agent sometimes retrieving an outdated policy chunk; I fixed it by adding a metadata filter on document version and re-indexing with stable chunk IDs.

## D. LLM Fundamentals (Must)

**17. What is attention / a transformer at a high level?**  
A transformer processes a sequence by letting every token look at every other token (attention) and decide what is relevant. This produces contextual representations. Stacking these layers lets the model capture long-range dependencies. The output of the final layer is used to predict the next token. **Mechanics:** project each token representation into a query, key and value. Compute `softmax(Q Kᵀ / √d_k) V`: the dot products score how much each token attends to every other, and the result is a weighted sum of values. Multi-head attention runs several such operations in parallel. Each block also has a feed-forward network, residual connections and normalisation; positional information (for example RoPE) supplies word order. Decoder-only models mask future tokens. Cost: standard attention compares every pair of tokens, so its cost grows quadratically with sequence length. See [Transformer diagram](DIAGRAMS-TARGET-ROLES.md#1-transformer--attention-high-level).

**18. What is a context window and what happens near the limit?**  
The context window is the maximum number of tokens the model can consider at once. Near the limit, you risk truncation of earlier messages, higher cost, and the “lost in the middle” effect where the model pays less attention to information in the center of a long prompt. RAG and summarization help stay within the window. The budget normally has to cover the input and the tokens generated in response, including any reasoning tokens the provider counts, so reserve space for the output instead of filling the whole window with input. If the request exceeds the limit and nothing is trimmed, the API usually returns an error.

**19. What is the KV cache and why does it matter for latency?**  
The KV cache stores the key and value tensors from previous tokens so the model does not recompute them for every new token. This makes autoregressive generation much faster after the first token. It is why streaming the first token can feel slower than subsequent tokens.

**20. Why do models hallucinate?**  
Models are trained to predict likely next tokens, not to verify facts. When the prompt lacks sufficient grounding or the model is unsure, it can generate plausible but incorrect text. In RAG we reduce this by retrieving relevant context and instructing the model to answer only from that context. **Hallucination vs misinformation:** a hallucination is a fabricated or incorrect output, often delivered confidently. It becomes misinformation when people present or accept it as true. Other sources also produce misinformation, including outdated documents and deliberately deceptive content (disinformation). Besides the training objective, gaps or bias in the training data and a lack of current external evidence increase hallucinations.

## E. Evaluation (Must)

**21. What is a golden set and how big should a first one be?**  
A golden set is a collection of questions with known correct answers or relevant documents. A first set of 30–50 examples is enough to start measuring retrieval and generation quality and to catch regressions. Expand it over time with real failure cases.

**22. Offline vs online evaluation?**  
Offline evaluation runs on a fixed golden set before deployment and is good for comparing changes. Online evaluation measures real user traffic (implicit feedback, thumbs up/down, escalation rate) after deployment. You need both.

**23. What is LLM-as-judge bias and how do you reduce it?**  
LLM judges can prefer longer answers, be inconsistent, or favor certain styles. Reduce bias by using clear rubrics, scoring specific dimensions (groundedness, relevance), averaging multiple judges or runs, and periodically checking the judge against human labels.

**24. Which metrics for retrieval vs generation?**  
Retrieval: Hit@K, MRR, nDCG, Context Precision/Recall. Generation: Faithfulness (groundedness), Answer Relevancy, Answer Correctness. RAGAS covers both. Track them separately so you know whether a failure is retrieval or generation.

## F. Security (Must)

**25. What is indirect prompt injection?**  
Indirect prompt injection occurs when malicious instructions are hidden in data the agent retrieves or receives from a tool (for example, a document or webpage), rather than in the user’s direct input. The agent may then follow those instructions. Guardrails on retrieved content and tool outputs are needed, not only on the user message.

**26. How do you apply least-privilege to tools?**  
Give each tool only the permissions it needs. Prefer read-only tools where possible. Require human approval for destructive or side-effect actions. Validate and sanitize tool arguments. Scope tools by user or tenant.

**27. Where do guardrails sit (input, tool, output)?**  
Input guardrails check the user message. Tool guardrails validate arguments and check tool outputs (including retrieved text) for injection or policy violations. Output guardrails check the final response before it reaches the user. All three layers are useful.

**28. How do you avoid leaking secrets in logs or prompts?**  
Never put API keys or credentials in prompts. Redact secrets before logging. Use environment variables and secret managers. Be careful with tool outputs that might contain sensitive data; filter or mask them before logging or returning to the model if needed.

## G. Production (Must)

**29. How would you stream tokens from FastAPI (SSE)?**  
Use a `StreamingResponse` with `media_type="text/event-stream"`. Yield tokens as Server-Sent Events as they arrive from the LLM. On the client, consume the stream and append tokens. This improves perceived latency.

**30. What belongs in Docker / docker-compose for a RAG agent?**  
The FastAPI app, the worker (if using a queue), the vector database or Postgres with pgvector, and Redis if you use a queue or cache. Use docker-compose to wire them together with environment variables and volumes for persistence.

**31. How do you set latency and cost budgets?**  
Define acceptable p95 latency and cost per request. Use smaller models for routing, cache embeddings and repeated results, limit max iterations, and monitor both metrics. Alert when they exceed the budget.

**32. Why pgvector (or similar) in the same Postgres as app data?**  
You can join vector search with regular SQL filters and transactions in one database. This simplifies operations (one backup, one connection pool) and makes metadata filtering and hybrid queries easier. It is a good default unless you need a specialized vector database at very high scale.

## H. RAG Hybrid / Eval (Must)

**33. When does hybrid search (dense + BM25) help?**  
When queries contain exact terms, names, or codes that dense retrieval might miss, or when vocabulary mismatch is high. BM25 catches keyword matches; dense catches semantic similarity. Combining them with RRF usually improves recall.

**34. What does a reranker do and where does it sit?**  
A reranker (usually a cross-encoder) takes the top candidates from retrieval and re-scores them for relevance to the query. It sits after retrieval and before generation. You typically retrieve 20–50 candidates and keep the top 5 after reranking.

**35. How do you measure retrieval quality?**  
Create a golden set of questions with known relevant chunks. Measure Hit@K, MRR, or Context Precision/Recall. Compare before and after changes such as hybrid search or reranking.

**36. What is a practical way to evaluate generation groundedness?**  
Use an LLM-as-judge with a clear rubric that checks whether every claim in the answer is supported by the retrieved context. Score Faithfulness. Manually review a sample of failures.

## I. Agent Design (Must)

**37. When would you use a single agent vs a multi-agent system?**  
Use a single agent when the task is cohesive and tools are sufficient. Use multi-agent when there are clear specialist roles that benefit from separation (for example, a researcher and a writer). Prefer the simpler design; multi-agent systems are harder to debug and more expensive. Splitting work also helps when independent subtasks can run in parallel, when each specialist needs only a small part of the context, or when agents should have different tool permissions. Each handoff can lose information, so pass structured results and trace the whole workflow.

**38. How do you design the escalation path in a support agent?**  
Define clear rules for when the agent should stop and hand off (low confidence, sensitive topic, user request, or policy violation). Use a human-in-the-loop interrupt so a human can review and respond. Log the reason for escalation.

**39. What belongs in the agent’s system prompt vs in code?**  
Put role, tone, and high-level instructions in the system prompt. Put hard constraints (max iterations, allowed tools, validation, approval requirements) in code. Do not rely on the prompt alone for security or critical business rules.

**40. How do you debug an agent that took the wrong path?**  
Look at the trace (LangSmith or equivalent). Check which tools were called, with what arguments, and what they returned. Compare against the expected trajectory. Fix the prompt, tool descriptions, or graph logic based on where it diverged.

---

## Legacy note
Questions about `SimpleSequentialChain`, `ConversationBufferMemory`, and older `create_retrieval_chain` patterns are **legacy**. Prefer LangChain 1.x / `create_agent` and LangGraph answers in interviews.

## Off-target (Skip unless asked)
Fine-tuning deep dives, voice agents, Telegram bots, DataFrame agents — appendix material, not core for the target stack.

Model-internals topics (MoE, MLA, speculative decoding, disaggregated prefill, FP4, rectified flow) are research/inference-engineer material and are **not** required for most app-layer GenAI roles. Keep them in an appendix if present.
