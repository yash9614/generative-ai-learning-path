# LangGraph RAG Architectures, Guardrails, LLM Gateway & LangSmith Evaluation

> **Eval numbers:** this repo contains no measured evaluation results yet. Any scores or thresholds shown are illustrative examples; real numbers come from running and evaluating [Project 1](../MUST-DO-PROJECTS.md#3-document-qa--rag-pipeline-production-path) (see its "Results: to be filled from Project 1" table).

> Source: [yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith](https://github.com/yash9614/Ultimate-gar-Bootcamp-Using-angchain-angGraph-Lngsmith) — `1-agenticrag.ipynb`, `1-AgenticRAG (1).ipynb`, `2-CorrectiveRAG.ipynb`, `4-AdaptiveRAG.ipynb`, `4-Selfreflection.ipynb`, `6-Iterativeretrieval.ipynb`, `3-COTRag.ipynb`, `5-QueryPlanningdecomposition.ipynb`, `7-answersynthesis.ipynb`, `ragmemory.ipynb`, `8-multiagent.ipynb`, `endtoendproject/`, `langchain_guardrails_crash_course.ipynb`, `llm_gateway_tutorial.ipynb`, `1-rag_evaluation.ipynb`, `3-Debugging/`.

Complements [LangGraph Workflows & Checkpointing](LANGGRAPH-WORKFLOWS-CHECKPOINTING.md) and [RAG Bootcamp: Ingestion, Multimodal & Alternatives](../03-RAG-Systems/RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md).

## 1. RAG as a LangGraph graph

The simplest bootcamp RAG graph uses a typed state and two nodes:

```python
class RAGState(BaseModel):
    question: str
    retrieved_docs: List[Document] = []
    answer: str = ""

builder = StateGraph(RAGState)
builder.add_node("retriever", retrieve_docs)
builder.add_node("responder", generate_answer)
builder.set_entry_point("retriever")
builder.add_edge("retriever", "responder")
builder.add_edge("responder", END)
```

The `endtoendproject/` turns this into a modular app: `config`, `document_ingestion`, `vectorstore`, `state`, `node` (retriever/responder, plus a ReAct variant with retriever and Wikipedia tools), `graph_builder`, and a Streamlit UI. Putting RAG in a graph makes it easy to add grading, retries, routing and memory later.

## 2. Agentic RAG

**Agentic RAG** lets the system reason, plan, choose retrieval tools, and retry or reflect, instead of always retrieving once.

`1-AgenticRAG (1).ipynb` builds two vector stores (LangGraph docs and LangChain docs), wraps each as a tool with `create_retriever_tool`, and lets an agent decide which to call. A `grade_documents` conditional edge checks relevance with a structured yes/no grader: relevant → `generate`, otherwise → `rewrite`.

Retriever tool descriptions matter: the model uses them to pick the right source.

## 3. Corrective RAG (CRAG)

```mermaid
flowchart LR
    S[START] --> R[retrieve]
    R --> G[grade_documents]
    G -->|all relevant| GEN[generate]
    G -->|some irrelevant| T[transform_query]
    T --> W[web_search_node]
    W --> GEN
    GEN --> E[END]
```

- **Retrieval grader:** `with_structured_output(GradeDocuments)` returns `binary_score` "yes"/"no" for each document.
- In the notebook, **any** irrelevant document sets `web_search = "Yes"`; relevant documents are kept and web results are appended.
- **Question re-writer:** rewrites the question for web search.
- **Web search:** `TavilySearchResults(k=3)`; results are joined into one `Document`.

Trade-off: better answers when the index lacks information, at the cost of grader calls, web search cost, and untrusted web content.

## 4. Adaptive RAG

Adaptive RAG adds **routing** before retrieval and **answer checks** after generation.

```mermaid
flowchart TD
    S[START] --> RT{route_question}
    RT -->|web_search| W[web_search]
    RT -->|vectorstore| R[retrieve]
    W --> GEN[generate]
    R --> GD[grade_documents]
    GD -->|no relevant docs| TQ[transform_query]
    TQ --> R
    GD -->|relevant docs| GEN
    GEN --> CG{hallucination + answer grader}
    CG -->|useful| E[END]
    CG -->|not supported| GEN
    CG -->|not useful| TQ
```

- **Router:** structured output choosing `web_search` or `vectorstore`.
- **Document grading:** keep relevant documents; if none remain, rewrite the query and retrieve again.
- **Hallucination grader:** is the answer grounded in the documents?
- **Answer grader:** does the answer address the question?
- Decisions: grounded and useful → end; not grounded → regenerate; grounded but not useful → rewrite query.

Gotcha: the "not supported" → `generate` loop has **no attempt limit** in the notebook, so a stubborn case can loop until LangGraph's recursion limit. Add a counter and a fallback.

## 5. Self-reflection and iterative retrieval

- **Self-reflection (`4-Selfreflection.ipynb`):** retrieve → generate → reflect ("YES if complete and correct, otherwise NO with explanation") → if not satisfied and `attempts < 2`, retrieve again; otherwise finish.
- **Iterative retrieval (`6-Iterativeretrieval.ipynb`):** retrieve → answer → reflect → if not verified and `attempts < 2`, **refine the query** → retrieve again.

Both keep an `attempts` counter, which bounds the loop. Gotcha: the iterative notebook parses reflection text with `"yes" in feedback`, which also matches "not yes"-style or explanatory text containing "yes"; structured output is more reliable.

## 6. Chain-of-thought RAG and query planning

`3-COTRag.ipynb` and `5-QueryPlanningdecomposition.ipynb` use the same shape:

1. **Planner:** break the question into 2–3 reasoning steps or sub-questions.
2. **Retriever:** retrieve documents for each sub-question.
3. **Responder:** synthesize a final answer from all retrieved documents.

This helps complex, multi-part questions. Costs: extra LLM call for planning, more retrievals, and duplicate documents that should be deduplicated.

## 7. Answer synthesis from multiple sources

`7-answersynthesis.ipynb` retrieves from **internal docs**, a **YouTube transcript** (mocked), **Wikipedia** and **arXiv**, stores each result in state, and synthesizes one answer with labelled sections (`[Internal Docs]`, `[Wikipedia]`, ...). The notebook chains the retrieval nodes sequentially; independent retrievals could run in parallel to reduce latency. Label sources so the answer can cite them, and handle sources that return nothing.

## 8. RAG with persistent memory

`ragmemory.ipynb` builds a RAG agent that can call a retriever tool, then generate using retrieved content, compiled with a checkpointer and invoked with a `thread_id`. Conversation history is kept per thread, so follow-up questions can use earlier turns. Use a persistent checkpointer for memory that survives restarts, and separate thread ids per user.

## 9. Multi-agent RAG

`8-multiagent.ipynb` shows three patterns:

| Pattern | Idea |
|---------|------|
| **Network** | Agents hand off to each other (research agent → blog writer) |
| **Supervisor** | `create_supervisor` routes work to research and math agents |
| **Hierarchical teams** | A top-level supervisor manages teams (research team: search + web scraper; document team: writer, note taker, chart generator) |

Retrieval tools are created per source. The hierarchical example uses `PythonREPL`, which executes code locally — sandbox it.

## 10. Guardrails with LangChain

`langchain_guardrails_crash_course.ipynb`:

| Type | How | Pros / cons |
|------|-----|-------------|
| **Deterministic** | Rules, regex, keyword lists, validation | Fast, predictable; misses paraphrases |
| **Model-based** | An LLM classifier judges safety | Flexible; slower, costs, can be wrong |

- **PII middleware:** built-in PII types with strategies such as redaction or blocking.
- **Human-in-the-loop middleware:** pause before sensitive tools; approve or reject.
- **Before-agent hook:** input filter that blocks unsafe requests.
- **After-agent hook:** output safety check.
- **Layered guardrails:** combine several checks; the healthcare example adds a domain content filter and a medical output validator.

## 11. LLM gateway with LiteLLM

`llm_gateway_tutorial.ipynb` shows a gateway that gives one interface to many providers:

- **Unified API:** change the `model` string to switch providers.
- **Fallbacks:** a chain such as GPT → Claude → Groq when the primary fails.
- **Cost tracking:** USD cost per call.
- **Caching:** in-memory (or Redis) so repeated questions are served from cache.
- **Routing and load balancing:** `least-busy` and `latency-based-routing` across deployments.

## 12. LangSmith tracing and evaluation

`1-rag_evaluation.ipynb`:

1. Enable tracing: `LANGSMITH_TRACING="true"` and a LangSmith API key from the environment.
2. Create a **dataset** of examples with `inputs` (question) and `outputs` (reference answer).
3. Wrap the app; `@traceable()` on `rag_bot` records inputs, retrieved documents and outputs.
4. Define **evaluators** and run `client.evaluate(target, data=dataset_name, evaluators=[...], experiment_prefix=...)`.

| Evaluator | Compares | Needs reference? |
|-----------|----------|------------------|
| **Correctness** | Answer vs reference answer | Yes |
| **Relevance** | Answer vs question | No |
| **Groundedness** | Answer vs retrieved documents | No |
| **Retrieval relevance** | Retrieved documents vs question | No |
| **Concision** (chatbot) | Output length < 2× reference length | Yes |

The RAG graders use structured output schemas with an `explanation` field **before** the verdict, so the judge reasons before grading. Comparing experiments (for example `gpt-4o-mini` vs `gpt-4-turbo`) on the same dataset shows which configuration performs better.

`3-Debugging/` contains a `langgraph.json` that registers a graph (`openai_agent.py:agent`) for LangGraph tooling, with keys loaded from `.env`.

## Practice

- [ ] Build the two-node RAG graph, then add document grading.
- [ ] Implement CRAG with web-search fallback.
- [ ] Implement Adaptive RAG and add an attempt limit to the regeneration loop.
- [ ] Build iterative retrieval with query refinement and a retry cap.
- [ ] Create a LangSmith dataset and run correctness, relevance, groundedness and retrieval-relevance evaluators.
- [ ] Add input and output guardrails to a RAG chatbot.

**Next:** [Important Questions §18–19](../IMPORTANT-QUESTIONS.md#18-rag-bootcamp-important-rag-concepts-langgraph-rag--langsmith-answered)

## 13. Offline Guardrail Checks

[Starter 13](../starter-templates/13_guardrails_offline_checks.py) turns the guardrail layers above into deterministic tests that run without a model:

1. Pydantic schema validation of structured output.
2. PII detection and span-based redaction.
3. Prompt-injection heuristics for user input and retrieved documents.
4. Tenant and role filters applied before retrieval.
5. Tool allow-lists, argument checks and approval for risky actions.

```bash
uv run python starter-templates/13_guardrails_offline_checks.py --self-test
```

Inspired by [Class 56 — guardrails and security](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-56-31-Oct-2026-Guradrails-and-Security-Part-1) by Sunny Savita. Class 57 repeats the same notebooks.
