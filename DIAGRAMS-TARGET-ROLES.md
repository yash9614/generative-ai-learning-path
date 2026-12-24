# Diagrams — Target Role Additions

> Companion to [ARCHITECTURE-DIAGRAMS.md](ARCHITECTURE-DIAGRAMS.md).  
> Diagrams 6, 7, and 8 have been corrected and expanded based on review feedback.  
> Diagrams 1, 3, 9 and 10 have been redrawn with more detail, and diagram 4 now shows that the interrupted node re-runs from its start on resume.

---

## 1. Transformer / Attention (high level)

```mermaid
flowchart TD
    Text[Input text] --> Tok[Tokenizer: sub-word token IDs]
    Tok --> Emb[Token embeddings]
    Pos[Positional information<br/>learned positions or RoPE] --> Emb
    Emb --> Bin
    subgraph Block[Transformer block - repeated N times]
        LN1[Layer norm] --> QKV[Project to Q, K, V per head]
        QKV --> Scores[Scaled dot-product scores<br/>QK^T / sqrt d_k]
        Scores --> Mask[Causal mask:<br/>no looking at future tokens]
        Mask --> Soft[Softmax -> attention weights]
        Soft --> WV[Weighted sum of V<br/>multi-head outputs concatenated]
        WV --> Res1[Add residual + layer norm]
        Res1 --> FFN[Feed-forward network<br/>expand, nonlinearity, project back]
        FFN --> Res2[Add residual]
    end
    Bin[Block input] --> LN1
    Res2 --> More{More blocks?}
    More -->|Yes| LN1
    More -->|No| Head[Final norm + LM head<br/>logits over vocabulary]
    Head --> Sample[Softmax + sampling<br/>temperature / top-p]
    Sample --> Next[Next token]
    Next -.->|append and repeat| Tok
```

**Key points:** attention lets each token mix information from earlier tokens; the feed-forward network transforms each token independently; residuals and layer norms keep deep stacks trainable; generation is autoregressive — the new token is fed back in.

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
    Start([START]) --> In[Input written to state<br/>thread_id selects the checkpoint thread]
    In --> Router{Conditional edge<br/>routing function}
    Router -->|retrieve| A[Node A: dense retriever]
    Router -->|retrieve| B[Node B: BM25 retriever<br/>same step, runs in parallel]
    A -->|writes docs_a| Merge{Key docs has a reducer?<br/>Annotated list, operator.add}
    B -->|writes docs_b| Merge
    Merge -->|Yes| Red[Reducer combines both writes<br/>docs = docs_a + docs_b]
    Merge -->|No| Err[InvalidUpdateError:<br/>Can receive only one value per step]
    Red --> C[Node C: rerank + generate]
    C --> Loop{Done?}
    Loop -->|No, e.g. tool call needed| Router
    Loop -->|Yes| End([END])
    Red -.->|after each superstep| CP[(Checkpointer saves state)]
    C -.-> CP
```

**Key points:** a graph is state + nodes + edges; nodes return partial updates that are merged into state. Parallel writes to the **same key in the same step** need a reducer, otherwise LangGraph raises `InvalidUpdateError`. Across sequential steps a key without a reducer simply keeps the latest value.

## 4. Interrupt and Resume

```mermaid
flowchart TD
    Run[graph.invoke] --> Hit{interrupt called?}
    Hit -->|Yes| Pause[State checkpointed]
    Pause --> Human[Human reviews / decides]
    Human --> Resume[Command resume=decision]
    Resume --> Rerun[Interrupted node re-runs from its start<br/>interrupt returns the decision]
    Rerun --> Next[Next node or END]
    Hit -->|No| Next[Next node or END]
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
flowchart TD
    Change[Build or change the RAG / agent] --> Golden[(Golden set:<br/>questions + expected sources / answers)]
    Golden --> Run[Offline eval run<br/>LangSmith dataset or RAGAS]
    Run --> Ret[Retrieval metrics:<br/>Hit@K, MRR, context precision/recall]
    Run --> Gen[Generation metrics:<br/>faithfulness, answer relevancy<br/>LLM-as-judge with rubric]
    Ret --> Gate{Meets release gate<br/>vs baseline?}
    Gen --> Gate
    Gate -->|No| Diagnose{Where did it fail?}
    Diagnose -->|Retrieval| FixR[Fix chunking, hybrid search,<br/>filters or reranker]
    Diagnose -->|Generation| FixG[Fix prompt, citations<br/>or model choice]
    FixR --> Change
    FixG --> Change
    Gate -->|Yes| Ship[Ship]
    Ship --> Online[Online monitoring on traces:<br/>latency P50/P99, errors, cost, feedback]
    Online -->|New failures| Golden
    Online --> Results[Record measured results<br/>from Project 1]
```

**Key points:** evaluate retrieval and generation separately so you know what to fix; compare against a baseline on the same golden set; feed production failures back into the golden set. Any eval numbers quoted in interviews must come from real runs (Project 1), not examples.

## 10. Command / Send

```mermaid
flowchart TD
    subgraph Cmd[Command: update state and route from inside a node]
        Agent[Agent node decides] --> C1["return Command(update={...}, goto='reviewer')"]
        C1 --> Upd[State updated]
        C1 --> Rev[Reviewer node]
        Agent -->|no handoff| Fin[Finalize node]
    end

    subgraph SendFlow[Send: dynamic map-reduce fan-out]
        Split[Split node: one item per document] --> SE[Conditional edge returns<br/>Send 'summarize' for each item]
        SE --> W1[summarize: doc 1]
        SE --> W2[summarize: doc 2]
        SE --> W3[summarize: doc N]
        W1 --> Join[Reducer joins summaries<br/>Annotated list, operator.add]
        W2 --> Join
        W3 --> Join
        Join --> Reduce[Reduce node: combine into final report]
    end
```

**Key points:** `Command(update=..., goto=...)` lets a node change state and pick the next node itself (useful for handoffs); a conditional edge returning a list of `Send(node, payload)` launches one worker per item with its own input, and a reducer merges their outputs before the reduce step.

