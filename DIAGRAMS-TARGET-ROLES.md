# Diagrams — Target Role Additions

> Companion to [ARCHITECTURE-DIAGRAMS.md](ARCHITECTURE-DIAGRAMS.md).  
> Diagrams 6, 7, and 8 have been corrected and expanded based on review feedback.

---

## 1. Transformer / Attention (high level)

```mermaid
flowchart LR
    Tokens --> Embed
    Embed --> Attn[Self-Attention]
    Attn --> FFN[Feed Forward]
    FFN --> Next[Next Token]
```

## 2. Hybrid Search → Rerank

```mermaid
flowchart TD
    Q[Query] --> Dense[Dense Search]
    Q --> BM25[BM25]
    Dense --> RRF[RRF Fusion]
    BM25 --> RRF
    RRF --> Rerank[Cross-Encoder Reranker]
    Rerank --> TopK[Top-K Context]
```

## 3. LangGraph Basics

```mermaid
flowchart TD
    S[State] --> N1[Node A]
    S --> N2[Node B - parallel]
    N1 --> R[Reducer merges updates]
    N2 --> R
    R --> Next[Next node or END]
```

## 4. Interrupt and Resume

```mermaid
flowchart TD
    Run[graph.invoke] --> Hit{interrupt called?}
    Hit -->|Yes| Pause[State checkpointed]
    Pause --> Human[Human reviews / decides]
    Human --> Resume[Command resume=decision]
    Resume --> Cont[Graph continues from interrupt]
    Hit -->|No| Cont
```

## 5. Supervisor Multi-Agent

```mermaid
flowchart TD
    User --> Sup[Supervisor decides]
    Sup --> A[Specialist A]
    Sup --> B[Specialist B]
    A -->|result| Sup
    B -->|result| Sup
    Sup --> Out[Final answer]
```

## 6. MCP Client / Server (corrected)

```mermaid
flowchart TD
    Agent[Agent / MCP Client] -->|1. list_tools| Server[MCP Server]
    Server -->|tool schemas| Agent
    Agent -->|2. call_tool name + args| Server
    Server -->|3. execute| Tool[Tool implementation]
    Tool -->|result| Server
    Server -->|4. tool result| Agent
    Agent -->|observation to model| Model[LLM]
```

**Flow:** Client discovers tools → model chooses a tool → client calls the tool → server executes and returns the result → result becomes an observation.

## 7. Production Deployment (corrected)

```mermaid
flowchart TD
    User --> API[FastAPI app]
    API --> Agent[Agent / RAG logic]
    Agent --> PG[(Postgres + pgvector)]
    Agent --> LLM[LLM API]

    subgraph Packaging
        Compose[docker-compose]
        Compose -.->|runs| API
        Compose -.->|runs| PG
    end
```

**Note:** Docker / docker-compose is packaging and orchestration, not a step in the request path. The request flows User → FastAPI → Agent → Postgres/LLM.

## 8. Guardrail Layers & Indirect Prompt Injection (corrected)

```mermaid
flowchart TD
    UserIn[User input] --> G1[Input guardrail]
    G1 --> Agent[Agent]
    Agent --> Retrieve[Retrieve / call tool]
    Retrieve --> Content[Retrieved text or tool output]
    Content --> G2[Tool / content guardrail]
    G2 -->|clean| Agent
    Agent --> G3[Output guardrail]
    G3 --> Out[Final response]

    Inj[Indirect injection lives in retrieved text or tool output] -.-> Content
```

**Key point:** Indirect prompt injection arrives through retrieved documents or tool results, not the original user message. The guard that catches it sits on the content coming back from retrieval or tools, not only on the initial input.

## 9. Eval Loop

```mermaid
flowchart LR
    Build[Build change] --> Golden[Golden set]
    Golden --> Run[Offline eval]
    Run --> Fix[Fix retrieval or prompt]
    Fix --> Run
    Run --> Ship[Ship + online monitoring]
```

## 10. Command / Send

```mermaid
flowchart TD
    Node[Node] --> Cmd{Decision}
    Cmd -->|Command goto| Next[Chosen next node]
    Cmd -->|Send| Workers[Parallel worker nodes]
    Workers --> Join[Reducer joins results]
```
