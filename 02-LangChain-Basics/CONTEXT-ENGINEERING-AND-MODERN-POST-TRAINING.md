# Context Engineering, Protocols (MCP & A2A), Modern Post-Training, Evaluation & Guardrails

> Latest-trends guide (December 2026). Builds on [Prompt Engineering Patterns](PROMPT-ENGINEERING-PATTERNS.md) and [LangChain Building Blocks & Memory](LANGCHAIN-BUILDING-BLOCKS-AND-MEMORY.md), and connects to [Fine-Tuning with QLoRA](../06-Fine-tuning-HuggingFace/FINE-TUNING-QLORA-AND-CLASSIFICATION.md) and [LangGraph RAG, Guardrails & LangSmith Evaluation](../04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md).

---

## 1. From prompt engineering to context engineering

**Prompt engineering** focuses on *how you phrase* an instruction. **Context engineering** is the broader discipline of deciding *everything the model sees* on each call: system instructions, tool definitions, retrieved documents, memory, conversation history, examples, and intermediate tool results — and keeping that set small, relevant and well-ordered.

| | Prompt engineering | Context engineering |
|---|---|---|
| Focus | Wording, examples, output format | Selecting, compressing, ordering and isolating information |
| Typical unit | One prompt | The whole context window across an agent loop |
| Failure mode | Ambiguous instruction | Context bloat, stale/irrelevant info, conflicting instructions, injection |

### Context strategies for agents

| Strategy | Idea | Example |
|----------|------|---------|
| **Write** | Save information outside the window | Scratchpads, files, long-term memory stores |
| **Select** | Bring in only what's needed | Retrieval, memory lookup, choosing relevant tools |
| **Compress** | Reduce tokens while keeping meaning | Summarize old turns, trim tool outputs |
| **Isolate** | Keep contexts separate | Sub-agents with their own windows return short results |

```mermaid
flowchart TD
    SYS[System instructions] --> CTX[Context window for this call]
    TOOLS[Tool definitions] --> CTX
    MEM[Selected memory] --> CTX
    RAG[Retrieved documents] --> CTX
    HIST[Recent history / summaries] --> CTX
    TRES[Tool results] --> CTX
    CTX --> LLM[LLM]
    LLM --> OUT[Answer or tool call]
    OUT -->|write notes / update memory| MEM
    LLM -->|compress old turns| HIST
```

### Context rot and ordering

Longer contexts are not free: quality can degrade as irrelevant or conflicting tokens accumulate ("context rot"), cost and latency rise, and attention to the middle can weaken. Practical rules:

1. Keep stable content (instructions, tool schemas) at the **start** — also helps prefix caching (see [Modern Inference & Serving §3](../05-Advanced-Projects/MODERN-INFERENCE-AND-SERVING.md#3-prefix--prompt-caching)).
2. Put the current question and key evidence near the **end**.
3. Summarize or drop old tool outputs in long agent loops.
4. Prefer a few high-quality retrieved chunks over many mediocre ones.

---

## 2. Protocols: MCP and A2A (overview)

| Protocol | Connects | Core idea |
|----------|----------|-----------|
| **Model Context Protocol (MCP)** | An AI application/agent ↔ tools, data sources, prompts | Standard way to expose tools, resources and prompts from servers to clients; JSON-RPC based |
| **Agent-to-Agent (A2A)** | Agent ↔ agent | Lets agents from different frameworks discover each other (agent cards), exchange tasks and results |

```mermaid
flowchart LR
    U[User] --> H[Host app / agent]
    H <-->|MCP client| S1[MCP server: files]
    H <-->|MCP client| S2[MCP server: database]
    H <-->|MCP client| S3[MCP server: SaaS API]
    H <-->|A2A| A2[Remote specialist agent]
    A2 <-->|MCP| S4[Its own tools]
```

- MCP transports include local **stdio** and **Streamable HTTP** for remote servers; the specification is versioned by date (e.g. the 2025-11-25 revision).
- Both are open protocols hosted under the Linux Foundation: Anthropic created MCP and donated it to the Agentic AI Foundation (formed under the Linux Foundation in December 2025); Google donated A2A to the Linux Foundation.
- Rule of thumb: **MCP = agent to tools/data**, **A2A = agent to agent**. They are complementary.
- Security: treat tool descriptions and results as untrusted input, authenticate remote servers, and grant least privilege (see §5).

Interview questions on MCP/A2A: [INTERVIEW-ADDITIONS-TARGET-ROLES.md §B](../INTERVIEW-ADDITIONS-TARGET-ROLES.md#b-mcp-and-a2a-must) · diagram: [DIAGRAMS-TARGET-ROLES.md §6](../DIAGRAMS-TARGET-ROLES.md#6-mcp-client--server-corrected). Deeper hands-on MCP material lives in the companion [agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path).

---

## 3. Modern post-training

After pre-training, models are shaped by **post-training**:

```mermaid
flowchart LR
    PT[Pre-trained base model] --> SFT[Supervised fine-tuning<br/>instruction / chat data]
    SFT --> PREF[Preference tuning<br/>DPO and variants]
    SFT --> RL[Reinforcement learning<br/>RLHF / RLVR with GRPO]
    PREF --> A[Aligned assistant]
    RL --> A
    RL --> R[Reasoning model]
    R -->|distillation| SM[Small reasoning model]
```

### 3.1 Preference optimization

- **RLHF** trains a reward model from human preferences, then optimizes the policy with RL (e.g. PPO) while staying close to a reference model.
- **DPO (Direct Preference Optimization)** skips the separate reward model and RL loop: it directly trains on (prompt, chosen, rejected) pairs with a classification-style loss.
- Variants such as **ORPO**, **KTO** and **SimPO** change the data requirements or objective.

The DPO loss for a preference pair $(y_w, y_l)$ given prompt $x$ is

$$
\mathcal{L}_{\text{DPO}} = - \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right)
$$

where $\beta$ controls how far the policy may move from the reference model.

### 3.2 RLVR and GRPO

For tasks with checkable answers (math, code, structured formats), **RLVR** uses automatic verifiers as rewards, commonly optimized with **GRPO**, which normalizes rewards within a group of sampled responses instead of training a critic. Details and formulas: [Reasoning Models §2.3–2.4](../01-Foundations/REASONING-MODELS-AND-MODERN-ARCHITECTURES.md#23-rlvr-reinforcement-learning-with-verifiable-rewards).

### 3.3 Parameter-efficient methods: LoRA, QLoRA, DoRA

| Method | Idea | When |
|--------|------|------|
| **LoRA** | Freeze base weights; train low-rank matrices $A, B$ so $\Delta W = BA$ | Most fine-tuning on a GPU |
| **QLoRA** | LoRA on a 4-bit (NF4) quantized frozen base | Fit larger models on smaller GPUs |
| **DoRA** | Decompose weights into magnitude and direction; apply LoRA to the direction | Often closer to full fine-tuning quality at similar parameter counts |

$$
W' = W + \frac{\alpha}{r} BA, \qquad B \in \mathbb{R}^{d \times r}, \; A \in \mathbb{R}^{r \times k}
$$

Hugging Face **TRL** provides `SFTTrainer`, `DPOTrainer` and `GRPOTrainer` trainers; **PEFT** supports LoRA/DoRA (`use_dora=True` in the LoRA config).

### 3.4 Open-weight example: LoRA SFT on a small model

```python
# pip install trl peft transformers datasets accelerate
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

model_id = "Qwen/Qwen3-0.6B"          # small open-weight model
dataset = load_dataset("trl-lib/Capybara", split="train[:2000]")

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                  task_type="CAUSAL_LM")
args = SFTConfig(output_dir="qwen3-lora-sft", num_train_epochs=1,
                 per_device_train_batch_size=2, learning_rate=2e-4,
                 logging_steps=10)

trainer = SFTTrainer(model=model_id, args=args, train_dataset=dataset, peft_config=lora)
trainer.train()
trainer.save_model("qwen3-lora-sft")
```

For DPO, TRL's `DPOTrainer` takes a dataset with `prompt`, `chosen` and `rejected` columns; for GRPO, `GRPOTrainer` takes reward functions (e.g. a function that checks the final answer).

---

## 4. Evaluation: verifiable checks and LLM-as-a-judge

| Evaluation type | How | Strengths | Weaknesses |
|-----------------|-----|-----------|------------|
| **Exact / programmatic checks** | Compare with reference, run tests, validate schema | Cheap, reproducible, no judge bias | Only for checkable outputs |
| **Reference metrics** | Similarity to a reference answer (e.g. embedding similarity) | Simple | Misses correctness nuances |
| **LLM-as-a-judge** | A model grades outputs with a rubric (pointwise) or compares two outputs (pairwise) | Scales to open-ended answers | Biases: position, verbosity, self-preference; needs calibration |
| **Human review** | People score samples | Gold standard | Slow and costly |

```mermaid
flowchart LR
    DS[Golden dataset] --> APP[App / model under test]
    APP --> OUT[Outputs]
    OUT --> C1[Programmatic checks<br/>exact match, tests, schema]
    OUT --> C2[LLM-as-judge<br/>rubric, pairwise]
    OUT --> C3[Human spot checks]
    C1 --> REP[Scores + failure analysis]
    C2 --> REP
    C3 --> REP
    REP --> FIX[Improve prompt / context / model]
    FIX --> APP
```

Good practice:

1. Start with a small **golden set** of real tasks with expected outcomes.
2. Use programmatic checks wherever possible; use judges for open-ended quality.
3. Calibrate judges against human labels; randomize order in pairwise comparisons; ask for reasoning before the score.
4. Prefer an open-weight judge you can run yourself (Groq-hosted gpt-oss, or a local model via Ollama/vLLM) for reproducibility and privacy.
5. Run evaluations on every change (regression tests for prompts and models).

RAG-specific evaluation (Hit@K, RAGAS, LangSmith evaluators) is covered in [Production RAG Guide](../03-RAG-Systems/PRODUCTION-RAG-GUIDE.md) and [LangSmith Evaluation](../04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md).

### Pairwise judge example (Groq, open-weight)

```python
import os
from openai import OpenAI

client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")

def judge(question, answer_a, answer_b):
    prompt = (
        "You are an impartial judge. Compare two answers.\n"
        f"Question: {question}\n\nAnswer A:\n{answer_a}\n\nAnswer B:\n{answer_b}\n\n"
        "Explain briefly, then end with exactly one line: WINNER: A, WINNER: B, or WINNER: TIE."
    )
    resp = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return resp.choices[0].message.content

print(judge("What is a KV cache?", "It stores keys and values of past tokens.", "It is a database."))
```

---

## 5. Guardrails and prompt-injection defenses

**Prompt injection** happens when untrusted text (user input, web pages, retrieved documents, emails, tool results) contains instructions the model follows. **Indirect** injection hides those instructions in content the app reads.

Defense in depth:

| Layer | Examples |
|-------|----------|
| Input | Validate/limit input; classify risky prompts (e.g. open guard models such as Llama Prompt Guard 2, available on Hugging Face and Groq, or gpt-oss-safeguard) |
| Context | Mark retrieved/tool content as untrusted data with clear delimiters; never treat it as instructions |
| Model | Instruction hierarchy / training for robustness; structured outputs to limit what can be emitted |
| Tools | Least privilege, allow-lists, argument validation, human approval for irreversible actions |
| Output | Schema validation, PII/secret scanning, content filters, safe rendering (no raw HTML/JS) |
| Monitoring | Logging, tracing, red-team tests with known injection cases |

```mermaid
flowchart LR
    IN[User input] --> IG[Input guard]
    EXT[Retrieved docs / tool results<br/>UNTRUSTED] --> SEP[Delimit + label as data]
    IG --> M[LLM]
    SEP --> M
    M --> TG[Tool-call guard<br/>allow-list, validate args, approval]
    TG --> TOOLS[Tools with least privilege]
    M --> OG[Output guard<br/>schema, PII, content filter]
    OG --> APP[App / user]
```

No single guardrail is sufficient; combine deterministic checks with model-based classifiers and limit the damage a successful injection can do. For the broader OWASP risk list, jailbreaks and browser agents, see [LLM Security](../04-Agents-and-LangGraph/LLM-SECURITY-OWASP-AND-BROWSER-AGENTS.md). See also [Guardrails with LangChain](../04-Agents-and-LangGraph/LANGGRAPH-RAG-ARCHITECTURES-AND-LANGSMITH-EVAL.md#10-guardrails-with-langchain).

---

## Practice
1. Take a long agent conversation and apply write/select/compress/isolate: measure tokens before and after.
2. Reorder a RAG prompt so static instructions come first and the question last; check whether your provider reports cached tokens.
3. Fine-tune a small open model (e.g. a 0.5–1.5B instruct model) with LoRA using TRL on a free notebook GPU.
4. Build a 20-item golden set and compare an exact-match check with an open-weight LLM judge.
5. Write three indirect prompt-injection test cases for a RAG app and add delimiters + output validation.

## Important Questions
See [Appendix: model-internals questions (was IMPORTANT-QUESTIONS.md §20) → Context engineering, protocols, post-training, eval & guardrails](../APPENDIX-MODEL-INTERNALS.md#context-engineering-protocols-post-training-evaluation--guardrails).

**Back to:** [02-LangChain-Basics](README.md) · [Main README](../README.md)

