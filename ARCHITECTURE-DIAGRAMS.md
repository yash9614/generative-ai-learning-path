# 🗺️ Architecture Diagrams

Visual mental models for the main systems in this repo, drawn from `generative-ai-mastery/Materials` and `full-stack-ai-with-python`. Diagrams use Mermaid (rendered by GitHub).

| # | Diagram |
|---|---------|
| 1 | [RAG: ingestion vs query](#1-rag-ingestion-vs-query) |
| 2 | [Queued RAG with FastAPI + RQ](#2-queued-rag-with-fastapi--rq) |
| 3 | [LlamaIndex: Documents → Nodes → Index → Engines](#3-llamaindex-documents--nodes--index--engines) |
| 4 | [Interview Question Creator pipeline](#4-interview-question-creator-pipeline) |
| 5 | [Chat app request lifecycles (FastAPI / Chainlit / Telegram)](#5-chat-app-request-lifecycles) |
| 6 | [Agent loop with tools](#6-agent-loop-with-tools) |
| 7 | [Memory: session history, checkpointer, long-term memory](#7-memory-layers) |
| 8 | [QLoRA training and merge flow](#8-qlora-training-and-merge-flow) |
| 9 | [Voice agent pipeline](#9-voice-agent-pipeline) |

---

## 1. RAG: ingestion vs query

```mermaid
flowchart LR
  subgraph Ingestion["Ingestion (offline, when documents change)"]
    A[Documents: PDF / TXT / URLs / HTML news] --> B[Loaders]
    B --> C[Split into chunks + overlap]
    C --> D[Embedding model]
    D --> E[(Vector store: Chroma / FAISS / Qdrant / Pinecone)]
    C -. metadata: source, page, ticker .-> E
  end
  subgraph Query["Query (online, every question)"]
    Q[User question] --> QE[Same embedding model]
    QE --> R[Retriever: top-k / MMR / filters]
    E --> R
    R --> P[Prompt: context + question + citation rules]
    P --> L[LLM]
    L --> ANS[Answer + sources]
  end
```

Key idea: **index once, query many times**, and use the **same embedding model** on both sides.

---

## 2. Queued RAG with FastAPI + RQ

```mermaid
sequenceDiagram
  participant C as Client
  participant API as FastAPI
  participant R as Redis / Valkey (RQ)
  participant W as RQ Worker
  participant V as Vector DB
  participant L as LLM
  C->>API: POST /chat?query=...
  API->>R: enqueue(process_query, query)
  API-->>C: {status: queued, job_id}
  W->>R: fetch next job
  W->>V: similarity search
  V-->>W: top-k chunks
  W->>L: prompt with context
  L-->>W: answer
  W->>R: store result
  C->>API: GET /job-status?job_id=...
  API->>R: fetch_job(job_id)
  API-->>C: {status, result}
```

---

## 3. LlamaIndex: Documents → Nodes → Index → Engines

```mermaid
flowchart TD
  F[Files in folder] --> SDR[SimpleDirectoryReader<br/>+ file metadata]
  SDR --> D[Documents]
  D --> N[Nodes = chunks + metadata]
  N --> I[VectorStoreIndex]
  I --> P[(storage/: docstore, index_store, vector_store)]
  P --> I2[load_index_from_storage]
  I --> RET[Retriever]
  I --> QE[Query Engine<br/>single questions]
  I --> CE[Chat Engine<br/>multi-turn + history]
  I2 --> QE
  QE --> RESP[Response + source_nodes + scores]
```

---

## 4. Interview Question Creator pipeline

```mermaid
flowchart TD
  U[Upload PDF] --> S[Save with server-generated name]
  S --> L[PyPDFLoader → drop empty pages]
  L --> B[Large chunks → question generation]
  L --> SM[Small chunks → FAISS index]
  B --> Q[LLM: JSON list of questions]
  Q --> DD[De-duplicate + limit count]
  DD --> A[For each question: retrieve + answer]
  SM --> A
  A --> CSV[Per-job QA CSV]
  CSV --> DL[Download]
```

See starter [`starter-templates/02_fastapi_pdf_qa_csv.py`](starter-templates/02_fastapi_pdf_qa_csv.py).

---

## 5. Chat app request lifecycles

```mermaid
flowchart LR
  subgraph Chainlit
    CS[on_chat_start:<br/>create session history] --> CM[on_message]
    CM --> CH[cl.user_session history]
    CH --> CL[LLM]
    CL --> CR[Reply to this session]
  end
  subgraph Telegram
    TU[Update from Telegram] --> TH[Handler]
    TH --> TS[history_by_chat chat.id]
    TS --> TL[LLM]
    TL --> TR[send_message]
  end
  subgraph FastAPI
    FR[HTTP request] --> FV[Validate input / upload]
    FV --> FJ[Background job or direct call]
    FJ --> FL[LLM / pipeline]
    FL --> FO[JSON / file response]
  end
```

Common rule: **state is per session / chat / user**, never a shared global.

---

## 6. Agent loop with tools

```mermaid
flowchart TD
  U[User input: START] --> M[LLM decides next step]
  M -->|PLAN| M
  M -->|TOOL: name + input| T[Run tool function]
  T --> O[OBSERVE: tool output added to messages]
  O --> M
  M -->|OUTPUT| F[Final answer]
  M -. step limit reached .-> X[Stop safely]
```

---

## 7. Memory layers

```mermaid
flowchart LR
  MSG[Current user message] --> LLM[LLM]
  H[Session history<br/>buffer / window / summary] --> LLM
  CP[(LangGraph checkpointer<br/>per thread_id)] --> H
  LT[(Long-term memory<br/>mem0 / store per user_id)] -->|relevant facts| LLM
  LLM --> OUT[Reply]
  OUT --> H
  OUT --> LT
```

---

## 8. QLoRA training and merge flow

```mermaid
flowchart TD
  DS[Instruction dataset<br/>chat-template formatted] --> TR
  BM[Base model] --> Q[Load in 4-bit NF4<br/>BitsAndBytesConfig]
  Q --> LA[Attach LoRA adapters<br/>r, alpha, target_modules]
  LA --> TR[SFTTrainer training<br/>only adapters updated]
  TR --> AD[Save adapter weights]
  AD --> M[Reload base in FP16<br/>+ merge_and_unload]
  AD --> INF1[Inference: base + adapter]
  M --> INF2[Inference: merged standalone model]
  INF1 --> EV[Evaluate base vs fine-tuned]
  INF2 --> EV
```

---

## 9. Voice agent pipeline

```mermaid
flowchart LR
  MIC[Microphone] --> STT[Speech-to-Text]
  STT --> AG[LLM / agent loop with tools]
  AG --> TTS[Text-to-Speech]
  TTS --> SPK[Speaker]
  AG <--> TOOLS[Tools e.g. weather]
```

---

**Back to:** [Main README](README.md) · [Starter Templates](starter-templates/README.md) · [Mock Interviews](MOCK-INTERVIEWS-AND-RUBRICS.md)

## 10. LangChain LCEL RAG chain

```mermaid
flowchart LR
    Q[Question string] --> D{"dict of runnables"}
    D -->|context| R[retriever]
    R --> F[format_docs]
    D -->|question| P[RunnablePassthrough]
    F --> PR[Prompt]
    P --> PR
    PR --> L[LLM]
    L --> S[StrOutputParser]
    S --> A[Answer]
```

## 11. `create_agent` with middleware

```mermaid
flowchart LR
    S[Agent state] --> BM[before_model]
    BM --> WM[wrap_model_call]
    WM --> M[Model]
    M --> WM
    WM --> AM[after_model]
    AM --> C{tool_calls?}
    C -->|yes| WT[wrap_tool_call]
    WT --> T[Tools]
    T --> WT
    WT --> S
    C -->|no| O[Final / structured_response]
```

## 12. Human-approval pause and resume

```mermaid
sequenceDiagram
    participant U as Reviewer
    participant A as create_agent
    participant C as Checkpointer
    participant T as Gated tool
    U->>A: invoke(question, thread_id)
    A->>A: Model proposes gated tool call
    A->>C: Save paused state
    A-->>U: interrupts (approve / edit / reject)
    U->>A: Command(resume=decision), same thread_id
    A->>C: Load paused state
    alt approved or edited
        A->>T: Execute tool
        T-->>A: Result
    else rejected
        A->>A: Skip tool, explain
    end
    A-->>U: Final answer
```

## 13. Multi-source RAG

```mermaid
flowchart LR
    Q[Question] --> P{"RunnableParallel"}
    P --> W[Wikipedia retriever]
    P --> X[arXiv retriever]
    P --> V[Private vector retriever]
    W --> M[merge + dedupe]
    X --> M
    V --> M
    M --> PR[Prompt]
    PR --> L[LLM]
    L --> A[Answer with sources]
```

---

Guides: [LangChain 1.0 Runnables](02-LangChain-Basics/LANGCHAIN-1-RUNNABLES-LOADERS-AND-SPLITTERS.md) · [Retrieval Patterns](03-RAG-Systems/LANGCHAIN-RETRIEVAL-PATTERNS.md) · [Agents & Middleware](04-Agents-and-LangGraph/LANGCHAIN-AGENTS-MIDDLEWARE-AND-DEEP-AGENTS.md)

## 14. Corrective RAG (CRAG)

```mermaid
flowchart LR
    S[START] --> R[retrieve]
    R --> G[grade_documents]
    G -->|relevant| GEN[generate]
    G -->|irrelevant| T[transform_query]
    T --> W[web_search]
    W --> GEN
    GEN --> E[END]
```

## 15. Adaptive RAG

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
    GEN --> CG{grounded and useful?}
    CG -->|useful| E[END]
    CG -->|not supported| GEN
    CG -->|not useful| TQ
```

## 16. Semantic cache in front of RAG

```mermaid
flowchart LR
    Q[Question] --> N[normalize_query]
    N --> C{semantic_cache_lookup}
    C -->|hit| H[respond_from_cache]
    C -->|miss| RT[retrieve]
    RT --> G[generate]
    G --> W[cache_write]
    H --> O[Answer]
    W --> O
```

## 17. Multimodal RAG with CLIP

```mermaid
flowchart LR
    P[PDF] --> T[Text chunks]
    P --> I[Images]
    T --> CT[CLIP text embedding]
    I --> CI[CLIP image embedding]
    CT --> V[Unified vector index]
    CI --> V
    Q[Question] --> CQ[CLIP text embedding]
    CQ --> V
    V --> M[Text + images]
    M --> L[Vision LLM]
    L --> A[Answer]
```

## 18. LangSmith evaluation workflow

```mermaid
flowchart LR
    D[Dataset: questions + reference answers] --> EV[client.evaluate]
    APP[RAG app with @traceable] --> EV
    EV --> C[Correctness]
    EV --> RL[Relevance]
    EV --> GR[Groundedness]
    EV --> RR[Retrieval relevance]
    C --> X[Experiment results]
    RL --> X
    GR --> X
    RR --> X
```

Guides: [RAG Bootcamp Ingestion & Alternatives](03-RAG-Systems/RAG-BOOTCAMP-INGESTION-MULTIMODAL-AND-ALTERNATIVES.md) · [LangGraph RAG & LangSmith](04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md)
