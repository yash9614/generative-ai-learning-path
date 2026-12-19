# Diagrams — Target Role Additions

> Missing diagrams from the review. Companion to [ARCHITECTURE-DIAGRAMS.md](ARCHITECTURE-DIAGRAMS.md).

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
    RRF --> Rerank[Reranker]
    Rerank --> TopK[Top-K Context]
```

## 3. LangGraph Basics

```mermaid
flowchart TD
    S[State] --> N1[Node]
    S --> N2[Parallel Node]
    N1 --> R[Reducer]
    N2 --> R
    R --> Next[Next / Join]
```

## 4. Interrupt and Resume

```mermaid
flowchart TD
    Run[invoke] --> Hit{interrupt?}
    Hit -->|Yes| Pause[Checkpoint saved]
    Pause --> Human[Human decision]
    Human --> Resume[Command resume]
    Resume --> Cont[Continue]
    Hit -->|No| Cont
```

## 5. Supervisor Multi-Agent

```mermaid
flowchart TD
    User --> Sup[Supervisor]
    Sup --> A[Specialist A]
    Sup --> B[Specialist B]
    A --> Sup
    B --> Sup
    Sup --> Out[Final answer]
```

## 6. MCP Client / Server

```mermaid
flowchart LR
    Agent[Agent / Client] --> MCP[MCP]
    MCP --> Server[MCP Server]
    Server --> Tools[Tools]
    Tools --> Server
    Server --> Agent
```

## 7. Production: FastAPI + Docker + pgvector

```mermaid
flowchart TD
    User --> API[FastAPI]
    API --> App[Agent App]
    App --> PG[(Postgres + pgvector)]
    API --> Docker[Docker Compose]
    Docker --> API
    Docker --> PG
```

## 8. Guardrail Layers & Prompt Injection

```mermaid
flowchart TD
    In[User input] --> G1[Input guard]
    G1 --> Agent[Agent]
    Agent --> G2[Tool permission check]
    G2 --> Tool[Tool]
    Tool --> G3[Output guard]
    G3 --> Out[Response]
    Inj[Indirect injection in retrieved text] -.-> G1
    Inj -.-> G2
```

## 9. Eval Loop

```mermaid
flowchart LR
    Build[Build] --> Golden[Golden set]
    Golden --> Run[Run offline eval]
    Run --> Fix[Fix retrieval / prompt]
    Fix --> Run
    Run --> Ship[Ship + online monitor]
```

## 10. Command / Send

```mermaid
flowchart TD
    Node[Node] --> Cmd{Command?}
    Cmd -->|goto| Next[Chosen node]
    Cmd -->|Send| Workers[Fan-out workers]
    Workers --> Join[Join / reduce]
```
