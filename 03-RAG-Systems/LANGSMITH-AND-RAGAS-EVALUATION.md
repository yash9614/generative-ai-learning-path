# Evaluation with LangSmith and RAGAS

> **Eval numbers:** this repo contains no measured evaluation results yet. Any scores or thresholds shown are illustrative examples; real numbers come from running and evaluating [Project 1](../MUST-DO-PROJECTS.md#3-document-qa--rag-pipeline-production-path) (see its "Results: to be filled from Project 1" table).

> One guide for tracing, datasets, offline and online evaluation, the prompt hub, and RAGAS metrics. Complements [LangGraph RAG Architectures & LangSmith Evaluation](../04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md) and [Production RAG Guide](PRODUCTION-RAG-GUIDE.md). Judge LLM examples use open-weight models on **Groq**; Hugging Face models work through LangChain's `langchain-huggingface`.

Verified against `langsmith==0.18.3` and `ragas==0.4.4`.

---

## 1. Environment: use `LANGSMITH_*`

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_PROJECT=genai-learning
```

The older `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY` and `LANGCHAIN_PROJECT` names are legacy aliases; prefer `LANGSMITH_*`.

## 2. Tracing

LangChain/LangGraph calls are traced automatically when tracing is enabled. For your own functions use `@traceable`:

```python
from langsmith import traceable

@traceable(run_type="retriever")
def retrieve(question: str) -> list[str]:
    ...

@traceable(name="rag_pipeline")
def answer(question: str) -> str:
    docs = retrieve(question)
    ...
```

A **trace** is a tree of **runs** (retriever, prompt, LLM, tool) inside a **project**. Inspect inputs, outputs, latency, token usage and errors per step.

## 3. Datasets and Offline Evaluation

Offline evaluation runs your app on a fixed dataset of examples (inputs + optional reference outputs) and scores results. Use it before deploying changes.

```python
from langsmith import Client, evaluate

client = Client()
dataset_name = "rag-golden-set"
if not client.has_dataset(dataset_name=dataset_name):
    ds = client.create_dataset(dataset_name)
    client.create_examples(
        dataset_id=ds.id,
        examples=[
            {"inputs": {"question": "What does pgvector add?"},
             "outputs": {"answer": "Vector similarity search in PostgreSQL."}},
        ],
    )

def target(inputs: dict) -> dict:
    return {"answer": my_rag(inputs["question"])}

def contains_reference(outputs: dict, reference_outputs: dict) -> dict:
    ref = reference_outputs["answer"].lower()
    return {"key": "mentions_reference", "score": ref.split()[0] in outputs["answer"].lower()}

results = evaluate(target, data=dataset_name, evaluators=[contains_reference],
                   experiment_prefix="rag-v2")
```

Compare experiments side by side to see whether a prompt, chunking or retriever change helped.

## 4. Online Evaluation and Monitoring

- **Online evaluators** run on production traces (for example sampling 10% of runs) and score outputs without reference answers, e.g. with an LLM-as-judge for helpfulness or toxicity.
- **Monitoring dashboards** track latency (P50/P99), error rate, token usage, cost and feedback scores over time.
- **Alerts / automations** can notify you or trigger actions when metrics cross thresholds or filters match.

Use offline evals to catch regressions before release, and online evals + monitoring to catch drift and real-user failures after release.

## 5. Prompt Hub

The prompt hub stores versioned prompts so apps can pull a specific version instead of hard-coding prompt text:

```python
from langsmith import Client

client = Client()
prompt = client.pull_prompt("my-rag-prompt")          # latest commit
prompt_v = client.pull_prompt("my-rag-prompt:abcd1234")  # pinned commit
```

Pin versions in production so a prompt edit does not silently change behaviour.

## 6. RAGAS Metrics

| Metric | Question it answers | Needs |
|--------|---------------------|-------|
| **Faithfulness** | Is the answer supported by the retrieved context? | question, answer, contexts |
| **Answer relevancy** | Does the answer address the question? | question, answer (+ embeddings) |
| **Context precision** | Are relevant chunks ranked above irrelevant ones? | contexts + reference |
| **Context recall** | Did retrieval find the information needed for the reference answer? | contexts + reference |

```mermaid
flowchart LR
    Q[Question] --> R[Retriever] --> C[Contexts]
    C --> G[Generator] --> A[Answer]
    C --> CP[Context precision / recall]
    REF[Reference answer] --> CP
    C --> F[Faithfulness]
    A --> F
    Q --> AR[Answer relevancy]
    A --> AR
```

### Runnable example

```python
"""Evaluate a small RAG dataset with RAGAS using a Groq open-weight judge."""
import os

from openai import AsyncOpenAI
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import llm_factory
from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

samples = [
    SingleTurnSample(
        user_input="What does pgvector add to PostgreSQL?",
        retrieved_contexts=["pgvector adds vector similarity search to PostgreSQL."],
        response="pgvector adds vector similarity search to PostgreSQL.",
        reference="Vector similarity search.",
    ),
    SingleTurnSample(
        user_input="Which LangGraph feature saves state per thread?",
        retrieved_contexts=["LangGraph checkpointing saves graph state per thread."],
        response="Checkpointing saves graph state per thread.",
        reference="Checkpointing.",
    ),
]
dataset = EvaluationDataset(samples=samples)

judge_client = AsyncOpenAI(base_url="https://api.groq.com/openai/v1", api_key=os.environ["GROQ_API_KEY"])
judge = llm_factory("openai/gpt-oss-20b", provider="openai", client=judge_client)

from langchain_huggingface import HuggingFaceEmbeddings
embeddings = LangchainEmbeddingsWrapper(
    HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
)

result = evaluate(
    dataset=dataset,
    metrics=[Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()],
    llm=judge,
    embeddings=embeddings,
)
print(result)
```

Notes:
- RAGAS 0.4 exposes these metrics from `ragas.metrics`; the newer collections API (`ragas.metrics.collections`) uses a different calling style. Check the installed version.
- LLM-based metrics inherit judge bias; keep a small human-labelled set to sanity-check scores.
- Retrieval metrics that don't need an LLM (Hit@K, MRR) are cheap regression checks; see [Production RAG Guide](PRODUCTION-RAG-GUIDE.md).

## Practice
1. Trace a RAG call and find the slowest step.
2. Build a 20-question dataset and run offline evaluation before and after changing chunk size.
3. Run RAGAS faithfulness on 10 answers and inspect the lowest-scoring ones.

**Back to:** [03-RAG-Systems](README.md) · [Main README](../README.md)



> **Go deeper:** [`agentic-ai-learning-path`](https://github.com/yash9614/agentic-ai-learning-path) is the single home for LangSmith depth. The links below point to files on its `main` branch, which exist once the sessions 33–34 pull request there is merged.
> - Course MCP project (tools, prompts, resources, templates, subscriptions; HTTP and stdio): [examples/course-mcp-project](https://github.com/yash9614/agentic-ai-learning-path/blob/main/examples/course-mcp-project/README.md)
> - Course A2A project and A2A auth project (401 vs `REJECTED`, action-level scopes): [examples/course-a2a-project](https://github.com/yash9614/agentic-ai-learning-path/blob/main/examples/course-a2a-project/README.md) · [examples/course-a2a-auth-project](https://github.com/yash9614/agentic-ai-learning-path/blob/main/examples/course-a2a-auth-project/README.md)
> - LangSmith RAG tracing and evaluation demo (synthetic dataset, `client.evaluate`, P50/P99): [examples/langsmith-rag-eval](https://github.com/yash9614/agentic-ai-learning-path/blob/main/examples/langsmith-rag-eval/README.md)
> - Guides: [MCP prompts, resources, subscriptions and gaps](https://github.com/yash9614/agentic-ai-learning-path/blob/main/07-mcp-integration/MCP-RESOURCES-SUBSCRIPTIONS-AND-A2A-SECURITY.md) · [A2A and MCP interoperability](https://github.com/yash9614/agentic-ai-learning-path/blob/main/07-mcp-integration/A2A-AND-MCP-INTEROPERABILITY.md) · [LangSmith guide](https://github.com/yash9614/agentic-ai-learning-path/blob/main/06-workflows-and-routing/LLM-OBSERVABILITY-TRACING-AND-MONITORING.md)

## 7. DeepEval for RAG and Agent Evaluation

[Starter 11](../starter-templates/11_deepeval_rag_and_agent_eval.py) adds DeepEval next to RAGAS and LangSmith.

| Metric | Question it answers |
|--------|---------------------|
| Faithfulness | Is the answer supported by the retrieved context? |
| Answer relevancy | Does the answer address the question? |
| Contextual precision | Are relevant chunks ranked above irrelevant ones? |
| Contextual recall | Does the retrieved context cover the expected answer? |
| Contextual relevancy | How much of the retrieved context is relevant? |
| Tool correctness | Did the agent call the expected tools? (no judge model needed) |

The judge metrics need an LLM. The starter defaults to a deterministic offline judge so the pipeline can be tested without keys; that judge only checks the plumbing. For real scores use `--judge groq`, which points DeepEval's `LocalModel` at Groq's OpenAI-compatible endpoint with `openai/gpt-oss-20b`.

```bash
uv run --with "deepeval==4.3.7" python starter-templates/11_deepeval_rag_and_agent_eval.py --self-test
```

DeepEval is not a project extra: DeepEval 4.3.7 requires `click<8.4`, while the fine-tuning stack on Windows with Python 3.13 requires `click>=8.4.2`. Install it with `--with`, or in a separate environment.

Reference: [Class 58 — evaluation](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-58-14-Nov-2026-Evaluation) and [Class 59 — DeepEval and agent evaluation](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-59-15-Nov-2026-Evaluation-part-2-deepeval) by Sunny Savita.
