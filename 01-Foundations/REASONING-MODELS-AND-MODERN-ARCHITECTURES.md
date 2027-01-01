# Reasoning Models, Modern LLM Architectures & the 2025–2026 Open-Weight Landscape

> Latest-trends guide (December 2026). Fills concepts missing from the foundations stage: reasoning models and test-time compute, RLVR/GRPO, sparse Mixture-of-Experts, Multi-Head Latent Attention, hybrid linear-attention models, long-context RoPE/YaRN, modern quantization (FP8/FP4), diffusion transformers and rectified flow, and native multimodal "omni" models. Follows [Tokenization & LLM APIs](TOKENIZATION-AND-LLM-APIS.md) and [OpenAI API Parameters & Multimodal](OPENAI-API-PARAMETERS-AND-MULTIMODAL.md).

**Open-weight first:** every technique below can be studied with open-weight models through free providers such as **Groq** and **Hugging Face**, or locally with **Ollama / llama.cpp / vLLM / SGLang**. Proprietary APIs are mentioned only for comparison.

---

## 1. The 2025–2026 shift in one picture

```mermaid
flowchart LR
    A[Pre-training scaling<br/>more data + parameters] --> B[Post-training<br/>SFT → preference tuning → RLVR]
    B --> C[Reasoning models<br/>long chains of thought]
    C --> D[Test-time compute<br/>think longer / sample many]
    A --> E[Efficient architectures<br/>sparse MoE · MLA · hybrid linear attention]
    E --> F2[Cheaper long-context serving]
    D --> G[Distillation into small open models]
    F2 --> G
    G --> H[Open-weight models on Groq, HF, Ollama, vLLM]
```

Three trends explain most of what changed:

1. **Reasoning via reinforcement learning.** Models are trained to produce long chains of thought before answering, and to spend more compute at inference ("test-time compute").
2. **Efficiency-first architectures.** Sparse MoE, compressed KV caches (MLA), and hybrid attention make very large models and very long contexts affordable to serve.
3. **Open weights closing the gap.** Strong open-weight families (DeepSeek, Qwen, GLM, Kimi, MiniMax, Gemma, gpt-oss, Llama, Mistral) are released with downloadable weights, so learners can run, inspect, quantize and fine-tune them.

---

## 2. Reasoning models and test-time compute

### 2.1 What is a reasoning model?

A **reasoning model** is trained to generate intermediate reasoning tokens (often shown as a "thinking" trace, or returned in a separate reasoning field) before the final answer. Compared with a standard instruct model it:

- spends more output tokens per question (higher latency and cost),
- is stronger on math, code, logic and multi-step planning,
- can be less worth the cost for simple extraction, classification or formatting tasks.

Many open reasoning models expose a **reasoning effort** or **thinking on/off** switch (for example gpt-oss models accept a reasoning-effort level; some Qwen releases support toggling thinking in the chat template). Use low effort or non-thinking mode for easy tasks.

### 2.2 Test-time (inference-time) scaling

Instead of only scaling training, you can spend more compute **per query**:

| Strategy | How | Trade-off |
|----------|-----|-----------|
| Longer chain of thought | Let / encourage the model to reason for more tokens | Accuracy up on hard tasks; latency and output cost up |
| Parallel sampling (best-of-N) | Sample $N$ answers, pick one | Needs a selector (verifier, reward model, majority vote) |
| Self-consistency (majority vote) | Sample $N$, take the most common final answer | Works when answers are checkable/comparable |
| Sequential refinement | Generate → critique → revise | Extra calls; can fix errors but may also drift |
| Search (tree / beam over steps) | Explore multiple reasoning branches | Expensive; useful for planning |

For best-of-N with a perfect verifier, if each independent sample is correct with probability $p$, the chance that at least one sample is correct is

$$
P(\text{at least one correct}) = 1 - (1 - p)^N
$$

Without a reliable selector, the gain is smaller: majority vote only helps when correct answers agree and wrong answers disagree.

```mermaid
flowchart TD
    Q[Hard question] --> S1[Sample 1]
    Q --> S2[Sample 2]
    Q --> SN[Sample N]
    S1 --> V[Verifier / reward model / majority vote]
    S2 --> V
    SN --> V
    V --> A[Selected answer]
```

### 2.3 RLVR: Reinforcement Learning with Verifiable Rewards

**RLVR** trains a model with reinforcement learning where the reward comes from an **automatic checker** rather than a learned human-preference model:

- math: compare the final answer with the known answer,
- code: run unit tests,
- structured tasks: check format/schema validity.

Because the checker is cheap and hard to "fool" compared with a preference model, RLVR scales well. It is a key ingredient behind modern reasoning models such as DeepSeek-R1 (2025), whose training recipe combined large-scale RL with later supervised fine-tuning stages, and which released **distilled** dense models (1.5B–70B) built on Qwen and Llama bases.

### 2.4 GRPO: Group Relative Policy Optimization

**GRPO** (introduced with DeepSeekMath, widely used for reasoning RL) removes the separate **critic/value model** that PPO needs. For each prompt it samples a **group** of $G$ responses, scores each with the reward $r_i$, and computes the advantage **relative to the group**:

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G) + \varepsilon}
$$

- A response better than its group gets a positive advantage; a worse one gets a negative advantage.
- If **all** rewards in a group are equal (all correct or all wrong), every advantage is $0$ and that prompt gives no learning signal — one reason RLVR datasets need problems of the right difficulty.
- Memory saving: no critic network, so training large models with RL is cheaper.

Later variants (e.g. DAPO and Dr. GRPO) adjust details such as clipping and normalization; learn the base formula first.

```mermaid
flowchart LR
    P[Prompt] --> M[Policy model]
    M --> O1[Response 1 → reward r1]
    M --> O2[Response 2 → reward r2]
    M --> OG[Response G → reward rG]
    O1 --> N[Group-normalize rewards → advantages]
    O2 --> N
    OG --> N
    N --> U[Policy update + KL penalty to reference]
```

### 2.5 Reasoning distillation into small open models

Long reasoning traces from a large reasoning model can be used as **supervised fine-tuning data** for smaller models. Distilled open models (e.g. the DeepSeek-R1 distilled Qwen/Llama models) let you run reasoning locally or on free tiers. Trade-offs: distilled models inherit some of the teacher's verbosity and can "overthink" simple questions.

### 2.6 Try it (open-weight)

Groq (OpenAI-compatible endpoint, free tier with rate limits):

```python
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)
resp = client.chat.completions.create(
    model="openai/gpt-oss-20b",          # open-weight reasoning model hosted on Groq
    reasoning_effort="medium",           # low / medium / high
    messages=[{"role": "user", "content": "A bat and a ball cost $1.10. The bat costs $1 more than the ball. How much is the ball?"}],
)
print(resp.choices[0].message.content)
```

Hugging Face (download an open distilled reasoning model and run locally or on a free notebook GPU):

```python
from transformers import pipeline

pipe = pipeline("text-generation", model="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", device_map="auto")
messages = [{"role": "user", "content": "How many primes are there between 10 and 30?"}]
out = pipe(messages, max_new_tokens=1024)
print(out[0]["generated_text"][-1]["content"])
```

Locally, Ollama can serve distilled reasoning models (`ollama run deepseek-r1:1.5b`) with the same prompt. Check each provider's current model list — hosted model IDs change over time.

---

## 3. Efficient architectures

### 3.1 Sparse Mixture-of-Experts (MoE)

In a **sparse MoE** layer, the dense feed-forward block is replaced by many **expert** FFNs plus a **router** that sends each token to only the top-$k$ experts.

$$
y = \sum_{i \in \operatorname{TopK}(g(x))} g_i(x) \, E_i(x)
$$

- **Total parameters** determine memory/storage (all experts must be loaded).
- **Active parameters** per token determine most of the compute.
- Naming hint: `397B-A17B` means ~397B total, ~17B active parameters.

$$
\text{active ratio} = \frac{P_{\text{active}}}{P_{\text{total}}}
$$

| Aspect | Dense model | Sparse MoE |
|--------|-------------|------------|
| Compute per token | All parameters | Only routed experts (+ shared experts in some designs) |
| Memory to load | Proportional to parameters | Proportional to **total** parameters (all experts) |
| Training stability | Simpler | Needs load balancing across experts |
| Serving | Simple | Benefits from large batches; expert parallelism across GPUs |

Examples: Mixtral 8x7B, DeepSeek-V3 (671B total / 37B active), Qwen3-30B-A3B, gpt-oss-120b, Gemma 4 26B A4B, Qwen3.5-397B-A17B.

### 3.2 Attention variants and the KV cache

During generation, each layer stores **keys** and **values** for all previous tokens (the **KV cache**) so they are not recomputed.

$$
M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot S \cdot B \cdot b
$$

where $L$ = layers, $n_{\text{kv}}$ = key/value heads, $S$ = sequence length, $B$ = batch size, $b$ = bytes per element (2 for FP16/BF16, 1 for FP8).

| Attention | KV heads | Effect on KV cache |
|-----------|----------|--------------------|
| Multi-Head Attention (MHA) | = query heads | Largest cache |
| Grouped-Query Attention (GQA) | few groups shared by query heads | Smaller by $n_{\text{kv}} / n_{\text{q}}$ |
| Multi-Query Attention (MQA) | 1 | Smallest of the three |
| Multi-Head Latent Attention (MLA) | compressed latent vector (+ RoPE part) | Stores a low-rank latent per token instead of full K and V |

**MLA** (used in DeepSeek-V2/V3) compresses keys and values into a shared low-dimensional latent $c_t$ of size $d_c$ plus a small RoPE key component of size $d_r$. The per-token, per-layer cache is roughly $(d_c + d_r)$ elements instead of $2 \, n_h \, d_h$, which cuts memory and bandwidth for long contexts.

**Sliding-window / local attention** layers keep only the last $W$ tokens, so their cache is bounded by $W$ instead of $S$. Some models interleave local and global layers (e.g. Gemma 3).

### 3.3 Hybrid linear-attention / SSM-style models

Full-attention prefill cost grows quadratically with sequence length, and the KV cache grows linearly. **Linear attention** and **state-space model (SSM)** layers (Mamba-style) keep a fixed-size recurrent state, so per-token decode cost and state memory do not grow with context.

Recent open models use **hybrids**: mostly linear/recurrent layers with some full-attention layers to preserve precise recall. Examples:

- **Qwen3-Next** and **Qwen3.5** combine **Gated DeltaNet** linear-attention layers with full-attention layers (about 3:1) plus sparse MoE.
- Other families mix Mamba/SSM blocks with attention blocks.

Trade-off: hybrids are much cheaper for very long contexts, but pure recurrent layers can be weaker at exact lookup of distant tokens, which is why some full-attention layers are kept.

```mermaid
flowchart LR
    subgraph Dense["Dense full attention"]
        A1[Attn] --> A2[Attn] --> A3[Attn] --> A4[Attn]
    end
    subgraph Hybrid["Hybrid 3:1"]
        B1[Linear / DeltaNet] --> B2[Linear / DeltaNet] --> B3[Linear / DeltaNet] --> B4[Full attention]
    end
```

### 3.4 Long context: RoPE and YaRN

Most modern decoder LLMs use **Rotary Position Embeddings (RoPE)**, which rotate query/key vectors by an angle that depends on position. Models trained with a short context degrade when positions go beyond what they saw. **Position interpolation** scales positions down; **YaRN** extends this with frequency-dependent scaling and an attention-temperature adjustment, letting models be extended to longer contexts with relatively little further training.

Long-context caveats for applications:

- Advertised context length is not the same as **effective** context: retrieval accuracy can drop for facts buried in the middle ("lost in the middle").
- Long contexts increase prefill latency and KV-cache memory — RAG or context engineering is often cheaper than stuffing everything in.

### 3.5 Sparse attention for long context

DeepSeek-V3.2 introduced **DeepSeek Sparse Attention (DSA)**, which uses a lightweight "lightning indexer" to select the most relevant previous tokens for each query instead of attending to all of them, reducing long-context attention cost. DeepSeek-V4 (preview, April 2026) describes compressed sparse attention and heavily compressed attention to support very long (up to one-million-token) contexts.

---

## 4. Quantization: FP8, FP4, INT4

Quantization stores weights (and sometimes activations or the KV cache) with fewer bits.

| Format | Bits | Typical use | Notes |
|--------|------|-------------|-------|
| BF16 / FP16 | 16 | Training and full-precision inference | Baseline |
| FP8 (E4M3) | 8 | Datacenter inference on recent GPUs | Near-BF16 quality for many models; fast tensor-core kernels |
| MXFP4 | 4 (microscaling) | Native low-precision MoE weights (e.g. gpt-oss released in MXFP4) | Blocks of values share a scale |
| NVFP4 | 4 | NVIDIA Blackwell-oriented 4-bit format | Smaller blocks and higher-precision scales than MXFP4 |
| INT8 / INT4 | 8 / 4 | bitsandbytes, GPTQ, AWQ, GGUF | Very common for local use and fine-tuning |

Methods you will meet:

- **bitsandbytes** — on-the-fly 8-bit / 4-bit (NF4) loading; used by QLoRA.
- **AWQ** (Activation-aware Weight Quantization) — protects the weights most important to activations; popular INT4 format for GPU serving.
- **GPTQ** — layer-wise INT4 quantization using calibration data.
- **GGUF** — llama.cpp / Ollama file format with many quant levels (e.g. `Q4_K_M`, `Q5_K_M`, `Q8_0`).
- **KV-cache quantization** (FP8/INT8 KV) — reduces cache memory so larger batches or longer contexts fit.

Rough weight memory (ignoring overhead):

$$
\text{Memory (GB)} \approx \frac{P \times \text{bits per weight}}{8 \times 10^9}
$$

Quantization choices: see [Cheat Sheet §5](../CHEATSHEET-AND-DECISION-MATRICES.md#5-model-serving--quantization) and [§13](../CHEATSHEET-AND-DECISION-MATRICES.md#13-latest-genai-trends-decision-matrices-december-2026).

---

## 5. Image and video generation: Diffusion Transformers and rectified flow

- **Diffusion models** learn to reverse a gradual noising process. Older image models used U-Net backbones.
- **Diffusion Transformers (DiT)** replace the U-Net with a transformer operating on latent patches, which scales well with compute and data. Many modern image and video generators use DiT-style backbones.
- **Flow matching / rectified flow** trains the model to follow (approximately straight) paths from noise to data, which can allow fewer sampling steps.

Open-weight options for learning: **Stable Diffusion XL / 3.x** and **FLUX.1 [schnell]** (Apache-2.0, few-step) via Hugging Face `diffusers`, plus open video models. Hosted proprietary generators (DALL·E, Imagen, etc.) are convenient but paid; see [OpenAI API Parameters & Multimodal](OPENAI-API-PARAMETERS-AND-MULTIMODAL.md) for the API style.

```python
# pip install diffusers transformers accelerate torch
import torch
from diffusers import AutoPipelineForText2Image

pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16
).to("cuda")
image = pipe("a watercolor diagram of a transformer neural network").images[0]
image.save("diagram.png")
```

---

## 6. Native multimodal and "omni" models

Early multimodal apps sent images to a separate vision model or bolted a vision encoder onto an LLM. Newer **native multimodal** models are trained jointly on text, images, audio and sometimes video, and **omni** models can also produce speech output. Practical consequences:

- one model can handle document images, screenshots, audio and text in a single conversation,
- real-time voice agents can use speech-to-speech models instead of a separate STT → LLM → TTS chain (compare [Voice Agents](../05-Advanced-Projects/VOICE-AGENTS-AND-LOCAL-LLM-SERVING.md)),
- open examples include Gemma 3/4 (image input; Gemma 4 adds audio on smaller edge sizes), the Qwen-VL / Qwen-Omni families, and Llama 4 (native multimodal MoE).

---

## 7. Open-weight landscape snapshot (December 2026)

Model line-ups change monthly; treat this as orientation, not a ranking. Always check the model card for license, size and context length.

| Family | Organisation | Notes for learners |
|--------|--------------|--------------------|
| DeepSeek V3 / V3.2 / V4 | DeepSeek | Large MoE with MLA; V3.2 added sparse attention; V4 preview (April 2026) targets very long context |
| DeepSeek-R1 (+ distills) | DeepSeek | Reasoning via RL; distilled Qwen/Llama models are small enough to run locally |
| Qwen3 / Qwen3-Next / Qwen3.5 → Qwen3.8, Qwen4 | Alibaba | Many sizes; hybrid linear attention in Next/3.5; strong multilingual and coding models; smaller dense models suit local use |
| gpt-oss-120b / 20b | OpenAI | Open-weight MoE reasoning models released in MXFP4; available on Groq |
| Gemma 3 / Gemma 4 | Google | Open models incl. small edge sizes; multimodal; Gemma 4 includes "thinking" variants |
| Llama 3.x / Llama 4 | Meta | Widely supported by local and hosted runtimes; on Groq, Llama 3.1 8B and 3.3 70B are now enterprise-only |
| GLM-4.x / GLM-5.x | Zhipu AI | Strong open-weight MoE models in 2026 leaderboards |
| Kimi K2.x / K3 | Moonshot AI | Large open-weight MoE models focused on agentic/coding use |
| MiniMax M2.x / M3 | MiniMax | Open-weight models; M2.7 appears on Groq's preview list |
| Mistral / Mixtral | Mistral AI | Dense and MoE open models, efficient sizes |

**Where to run them for free / cheap:**

| Option | Best for |
|--------|----------|
| Groq API (free tier, rate-limited) | Fast hosted inference of open-weight models such as `openai/gpt-oss-20b`, `openai/gpt-oss-120b` |
| Hugging Face Hub + Inference Providers | Trying many open models, downloading weights, Spaces demos |
| Ollama / llama.cpp (GGUF) | Private local use on a laptop |
| vLLM / SGLang | High-throughput self-hosted serving on GPUs (see [Modern Inference & Serving](../05-Advanced-Projects/MODERN-INFERENCE-AND-SERVING.md)) |

---

## Practice
1. Ask the same hard logic question to a reasoning model with low vs high reasoning effort on Groq; compare answer quality, output tokens and latency.
2. Implement best-of-N with majority vote for a math problem using repeated calls and compare with a single sample.
3. Compute the KV-cache size for a GQA model at 8k and 128k context in FP16 and FP8 using the formula in §3.2 (the [offline verification script](../starter-templates/07_verify_modern_genai_concepts.py) checks the arithmetic).
4. Estimate the memory needed to load a 30B-A3B MoE model in BF16 vs INT4 and explain why total (not active) parameters matter.
5. Run an open image model with `diffusers` and compare 4-step vs 30-step sampling.

## Important Questions
See [Appendix: model-internals questions (was IMPORTANT-QUESTIONS.md §20) → Reasoning models & modern architectures](../APPENDIX-MODEL-INTERNALS.md#reasoning-models--test-time-compute).

**Next:** [Context Engineering & Modern Post-Training](../02-LangChain-Basics/CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md) · [Modern Inference & Serving](../05-Advanced-Projects/MODERN-INFERENCE-AND-SERVING.md)

**Back to:** [01-Foundations](README.md) · [Main README](../README.md)
