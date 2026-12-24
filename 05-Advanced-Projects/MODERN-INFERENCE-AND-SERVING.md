# Modern Inference & Serving: vLLM, SGLang, KV-Cache Management, Speculative Decoding & Structured Outputs

> Latest-trends guide (December 2026). Extends [Voice Agents & Local LLM Serving (Ollama + FastAPI)](VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md) and [Open Models & Quantized Models](../06-Fine-tuning-HuggingFace/OPEN-MODELS-LOCAL-AND-QUANTIZED.md) from running a model locally to serving open-weight models efficiently: continuous batching, PagedAttention, RadixAttention prefix caching, KV-cache sizing and quantization, prefill/decode disaggregation, speculative decoding, and constrained structured outputs.

**Open-weight first:** vLLM, SGLang, Ollama and llama.cpp are open-source engines for open-weight models, and Groq / Hugging Face host open-weight models behind OpenAI-compatible APIs. The same client code works across them by changing `base_url` and the model name.

---

## 1. Why serving engines matter

A naive loop that calls `model.generate()` once per request wastes the GPU: requests arrive at different times, prompts have different lengths, and generation produces one token per step. Modern engines add:

| Technique | What it does | Benefit |
|-----------|--------------|---------|
| **Continuous (in-flight) batching** | Adds new requests to the running batch as soon as others finish | Higher throughput, lower queueing |
| **PagedAttention (vLLM)** | Stores the KV cache in fixed-size blocks like OS virtual memory pages | Less fragmentation, more concurrent sequences |
| **Prefix / prompt caching** | Reuses KV cache of shared prompt prefixes | Faster time-to-first-token, lower cost |
| **RadixAttention (SGLang)** | Keeps cached prefixes in a radix tree and matches the longest shared prefix | Efficient reuse across multi-turn chats, few-shot prompts, agents |
| **Chunked prefill** | Splits long prompts into chunks interleaved with decode steps | Smoother latency for other requests |
| **Quantized weights / KV cache** | FP8, INT4 (AWQ/GPTQ), FP8 KV | Fits larger models/batches |

```mermaid
flowchart LR
    C[Clients / apps] --> Q[Request queue]
    Q --> S[Scheduler<br/>continuous batching]
    S --> P[Prefill<br/>process prompt]
    P --> K[(KV cache<br/>paged blocks / radix tree)]
    K --> D[Decode<br/>one token per step]
    D --> K
    D --> O[Stream tokens to client]
```

### Prefill vs decode

- **Prefill** processes the whole prompt in parallel and builds the KV cache. It is mostly **compute-bound**; it dominates **time to first token (TTFT)**.
- **Decode** generates one token at a time, reading the weights and KV cache each step. It is mostly **memory-bandwidth-bound**; it dominates **inter-token latency** and total generation time for long answers.

$$
\text{Total latency} \approx \text{TTFT (queue + prefill)} + N_{\text{output tokens}} \times \text{time per output token}
$$

---

## 2. KV-cache memory and why it limits concurrency

$$
M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot S \cdot B \cdot b
$$

- $L$ layers, $n_{\text{kv}}$ KV heads, $S$ tokens cached, $B$ concurrent sequences, $b$ bytes per element.
- GQA/MQA reduce $n_{\text{kv}}$; MLA stores a compressed latent instead (see [Modern Architectures §3.2](../01-Foundations/REASONING-MODELS-AND-MODERN-ARCHITECTURES.md#32-attention-variants-and-the-kv-cache)).
- KV-cache quantization (FP8) halves $b$ compared with FP16/BF16.

**Worked example (illustrative):** a GQA model with $L = 32$, $n_{\text{kv}} = 8$, $d_{\text{head}} = 128$, FP16 ($b = 2$):

- per token: $2 \cdot 32 \cdot 8 \cdot 128 \cdot 2 = 131{,}072$ bytes ≈ 0.125 MiB
- one 8,192-token sequence: ≈ 1 GiB
- 16 concurrent 8,192-token sequences: ≈ 16 GiB — often more than the model weights themselves.

The same model with MHA (32 KV heads) would need 4× more cache. The [offline verification script](../starter-templates/07_verify_modern_genai_concepts.py) checks these numbers.

### PagedAttention in one picture

```mermaid
flowchart TD
    L1[Logical sequence A: tokens 0-15] --> B0[Block 7]
    L1 --> B1[Block 2]
    L2[Logical sequence B: tokens 0-9] --> B2[Block 5]
    L2 --> B3[Block 9]
    B0 -.-> MEM[(GPU KV memory<br/>fixed-size blocks, allocated on demand)]
    B1 -.-> MEM
    B2 -.-> MEM
    B3 -.-> MEM
```

Instead of reserving one contiguous block for the maximum possible length of each sequence (which wastes memory on unused space), paged KV caches allocate small fixed-size blocks on demand and map logical token positions to physical blocks.

---

## 3. Prefix / prompt caching

If many requests share the same beginning (system prompt, tool definitions, few-shot examples, a long document), the engine can **reuse** the KV cache computed for that prefix.

- **Automatic prefix caching** (vLLM) hashes KV blocks of the prefix and reuses matching blocks.
- **RadixAttention** (SGLang) organizes cached prefixes in a radix tree, so requests that share different amounts of prefix reuse the longest match.
- Hosted APIs (including some open-weight providers) may offer **prompt caching** with discounted cached-input pricing; check the provider's docs.

**Application design tip:** put stable content (instructions, tools, documents) **first** and variable content (the user question) **last**, so the shared prefix is as long as possible.

### Cost math

Let $T$ be prompt tokens, $h$ the cached fraction, $p_{\text{in}}$ the input price, $d$ the cached-input discount factor (e.g. $d = 0.1$ means cached tokens cost 10%), and $O$ output tokens at price $p_{\text{out}}$:

$$
\text{Cost} = T(1 - h)\, p_{\text{in}} + T h \, d \, p_{\text{in}} + O \, p_{\text{out}}
$$

Savings grow with $h$: keep prompts stable and append-only across turns.

---

## 4. Disaggregated prefill and decode

Because prefill is compute-bound and decode is bandwidth-bound, running both on the same GPUs forces a compromise. **Disaggregated serving** runs prefill on some workers and decode on others, transferring the KV cache between them.

```mermaid
flowchart LR
    R[Request] --> PW[Prefill workers<br/>compute-bound]
    PW -->|transfer KV cache| DW[Decode workers<br/>bandwidth-bound]
    DW --> T[Streamed tokens]
```

- Good for large deployments with strict TTFT and inter-token latency targets.
- Adds KV-transfer overhead and operational complexity; unnecessary for small single-GPU setups.
- Both vLLM and SGLang support disaggregated prefill/decode configurations.

---

## 5. Speculative decoding

Decode is limited by memory bandwidth, and verifying several tokens in one forward pass costs little more than generating one. **Speculative decoding** exploits this:

1. A **draft** proposes $k$ next tokens (a small draft model, an extra prediction head, or n-gram lookups from the prompt).
2. The **target** model scores all $k$ proposed tokens in **one** forward pass.
3. Tokens are accepted up to the first mismatch; one extra token is sampled from a corrected distribution. The output distribution is preserved (with the standard rejection-sampling scheme).

If each drafted token is accepted independently with probability $\alpha$, the expected number of tokens produced per target forward pass (including the bonus token) is

$$
\mathbb{E}[\text{tokens per step}] = \frac{1 - \alpha^{k+1}}{1 - \alpha}
$$

```mermaid
sequenceDiagram
    participant D as Draft model / head
    participant T as Target model
    D->>T: propose k tokens
    T->>T: verify all k in one forward pass
    T-->>D: accept prefix + 1 corrected/bonus token
    Note over D,T: repeat until done - output matches target distribution
```

| Draft method | Idea | Notes |
|--------------|------|-------|
| Separate small model | Tiny model from the same family drafts tokens | Needs a compatible tokenizer |
| **EAGLE / EAGLE-3** | Lightweight head predicts future features/tokens using the target model's hidden states | Common high-acceptance option in vLLM and SGLang |
| Multi-Token Prediction (MTP) heads | Extra heads trained with the model propose tokens | Used by some model families |
| N-gram / prompt lookup | Copies continuations seen earlier in the prompt | Cheap; good for summarization/editing with repeated text |

Speculative decoding helps most at **low batch sizes** (latency-sensitive serving). At very high batch sizes the GPU is already busy, so the speed-up shrinks.

---

## 6. Constrained and structured outputs

Applications need outputs that parse reliably: JSON matching a schema, SQL, function-call arguments, enums.

| Approach | How | Reliability |
|----------|-----|-------------|
| Prompting "return JSON" | Ask nicely, parse afterwards | Can fail; needs retries |
| JSON mode | Engine guarantees JSON syntax | Valid JSON, but not necessarily your schema |
| **JSON Schema / structured outputs** | Engine constrains decoding to tokens allowed by the schema | Schema-valid output (semantic correctness still needs checks) |
| Grammar-guided decoding (e.g. EBNF / regex constraints) | A grammar or regex defines allowed token sequences; invalid tokens are masked | Strong guarantees for custom formats |

How it works: at each step a grammar/schema state machine computes which tokens can legally come next; logits of illegal tokens are set to $-\infty$ before sampling.

```mermaid
flowchart LR
    S[JSON Schema / grammar] --> SM[State machine of allowed next tokens]
    L[Model logits] --> MASK[Mask illegal tokens to -inf]
    SM --> MASK
    MASK --> SAMPLE[Sample next token]
    SAMPLE --> SM
```

Gotchas:

- Constraining **format** does not guarantee **correct content** (a schema-valid invoice can still have wrong totals).
- Very strict schemas can hurt reasoning if the model must emit the final JSON before thinking; some setups reason first, then format.
- Pydantic models can generate the JSON Schema for you.

### Open-weight examples

Groq (OpenAI-compatible) with JSON Schema:

```python
import json, os
from openai import OpenAI
from pydantic import BaseModel

class Ticket(BaseModel):
    category: str
    priority: int
    summary: str

client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")
resp = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[{"role": "user", "content": "Classify: 'My invoice shows a double charge.'"}],
    response_format={
        "type": "json_schema",
        "json_schema": {"name": "ticket", "schema": Ticket.model_json_schema()},
    },
)
ticket = Ticket.model_validate(json.loads(resp.choices[0].message.content))
print(ticket)
```

Hugging Face Transformers locally (prompt + Pydantic validation, retry on failure):

```python
import json
from pydantic import BaseModel, ValidationError
from transformers import pipeline

class Ticket(BaseModel):
    category: str
    priority: int
    summary: str

pipe = pipeline("text-generation", model="Qwen/Qwen3-1.7B", device_map="auto")
schema = json.dumps(Ticket.model_json_schema())

def extract(text, retries=2):
    messages = [
        {"role": "system", "content": "Reply with JSON only, matching this schema: " + schema},
        {"role": "user", "content": text},
    ]
    for _ in range(retries + 1):
        out = pipe(messages, max_new_tokens=200, do_sample=False)[0]["generated_text"][-1]["content"]
        cleaned = out.strip().strip("`").removeprefix("json").strip()  # drop optional Markdown code fences
        try:
            return Ticket.model_validate_json(cleaned)
        except (ValidationError, ValueError):
            continue
    raise ValueError("Model did not return schema-valid JSON")

print(extract("My invoice shows a double charge."))
```

Self-hosted vLLM exposes an OpenAI-compatible server, so the same client works with `base_url="http://localhost:8000/v1"`; vLLM and SGLang also support structured-output / grammar constraints (parameter names differ by engine and version — check their docs).

---

## 7. Choosing an engine

| Need | Good choice |
|------|-------------|
| Easiest local use on a laptop, simple API | Ollama (built on llama.cpp) |
| CPU / low-resource, GGUF files | llama.cpp |
| High-throughput GPU serving, broad model support | vLLM |
| Workloads with heavy prefix reuse (agents, multi-turn, few-shot), fast structured generation | SGLang |
| No GPU / no infra, open-weight models | Groq or Hugging Face Inference Providers |

### Quick start commands

```bash
# vLLM: OpenAI-compatible server on port 8000
pip install vllm
vllm serve Qwen/Qwen3-1.7B --enable-prefix-caching

# SGLang: OpenAI-compatible server on port 30000
pip install "sglang[all]"
python -m sglang.launch_server --model-path Qwen/Qwen3-1.7B --port 30000

# Call either with the OpenAI SDK: base_url="http://localhost:8000/v1" (vLLM)
```

---

## 8. Serving metrics to know

| Metric | Meaning |
|--------|---------|
| TTFT | Time to first token (queueing + prefill) |
| TPOT / ITL | Time per output token / inter-token latency |
| Throughput | Tokens per second (or requests per second) across all users |
| Goodput | Throughput that still meets latency SLOs |
| KV-cache utilization | How full the cache is; high values cause preemption/queueing |

Latency and throughput trade off: larger batches raise throughput but can increase per-request latency.

---

## Practice
1. Start vLLM or SGLang with a small open model (e.g. a 1–3B instruct model) and call it with the OpenAI SDK.
2. Send the same long system prompt twice and compare TTFT with prefix caching enabled vs disabled.
3. Compute KV-cache memory for your model at different context lengths and batch sizes; compare FP16 vs FP8 KV.
4. Enable speculative decoding (e.g. EAGLE or n-gram) and measure tokens/second at batch size 1.
5. Request JSON that matches a Pydantic schema and validate the response.

## Important Questions
See [Appendix: model-internals questions (was IMPORTANT-QUESTIONS.md §20) → Modern inference & serving](../APPENDIX-MODEL-INTERNALS.md#modern-inference--serving).

**Back to:** [05-Advanced-Projects](README.md) · [Main README](../README.md)
