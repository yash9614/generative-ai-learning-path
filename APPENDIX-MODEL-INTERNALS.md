# Appendix: Model Internals & Inference Topics

> These topics (MoE, MLA, speculative decoding, disaggregated prefill, FP4, rectified flow, etc.) are primarily relevant for research or inference-engineer roles.
>
> They are **not** required for most app-layer GenAI, RAG, or agentic system interviews.
>
> If you encounter them in an interview, a high-level answer is sufficient. Prefer the Must questions in [INTERVIEW-ADDITIONS-TARGET-ROLES.md](INTERVIEW-ADDITIONS-TARGET-ROLES.md) and [INTERVIEW-MUST-ANSWERS.md](INTERVIEW-MUST-ANSWERS.md) for preparation.

---

## High-level one-liners (only if asked)

- **Mixture of Experts (MoE):** The model routes each token to a subset of specialized “expert” layers instead of using all parameters, reducing compute per token.
- **Multi-head Latent Attention (MLA):** A memory-efficient attention variant that compresses the KV cache.
- **Speculative decoding:** A smaller model drafts tokens; the larger model verifies them in parallel, speeding up generation.
- **Disaggregated prefill:** Prefill (processing the prompt) and decode (generating tokens) are run on different hardware or processes for better utilization.
- **FP4 / low-precision formats:** Aggressive quantization formats used to reduce memory and increase throughput in inference.
- **Rectified flow:** A generative modeling approach that learns straighter paths between noise and data, used in some diffusion-style models.

---

*Keep this file as reference only. Do not prioritize it for interview preparation unless the role explicitly involves model training or inference systems.*

---

## 20. Latest GenAI Trends (December 2026): Reasoning, Architectures, Inference, Context & Post-Training

Answered questions on the latest-trends guides: [Reasoning Models & Modern Architectures](01-Foundations/REASONING-MODELS-AND-MODERN-ARCHITECTURES.md) · [Modern Inference & Serving](05-Advanced-Projects/MODERN-INFERENCE-AND-SERVING.md) · [Context Engineering & Modern Post-Training](02-LangChain-Basics/CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md) · offline checks in [starter-templates/07_verify_modern_genai_concepts.py](starter-templates/07_verify_modern_genai_concepts.py).

### Reasoning models & test-time compute

**T1. What is a reasoning model, and when would you not use one?**  
A model trained to generate intermediate reasoning tokens before its final answer. It is stronger on math, code, logic and multi-step planning, but uses more output tokens, latency and cost. For simple extraction, classification or formatting, a standard instruct model (or low reasoning effort / thinking off) is usually enough.

**T2. What is test-time compute (inference-time scaling)?**  
Spending more compute per query instead of only during training: longer chains of thought, sampling many answers (best-of-N, self-consistency), critique-and-revise loops, or search over reasoning steps. It trades latency and cost for accuracy on hard tasks.

**T3. With best-of-N and a perfect verifier, what is the probability of getting at least one correct answer?**  
If each independent sample is correct with probability $p$, then $1 - (1-p)^N$. Without a reliable verifier or selector, the practical gain is smaller; majority vote helps only when correct answers agree and wrong ones differ.

**T4. What is RLVR?**  
Reinforcement Learning with Verifiable Rewards: the reward comes from an automatic checker (answer match, unit tests, schema validation) instead of a learned preference model. Checkers are cheap and hard to game, so RLVR scales well for reasoning training.

**T5. How does GRPO differ from PPO?**  
GRPO removes PPO's separate critic/value model. For each prompt it samples a group of responses and computes each advantage relative to the group's rewards: $\hat{A}_i = (r_i - \operatorname{mean}(r)) / (\operatorname{std}(r) + \varepsilon)$. This saves memory and simplifies training.

**T6. What happens in GRPO if every response in a group gets the same reward?**  
All advantages are zero, so the prompt gives no learning signal. RLVR data therefore needs problems that are neither always solved nor always failed by the current model.

**T7. What is reasoning distillation?**  
Using reasoning traces from a large reasoning model as supervised fine-tuning data for smaller models (e.g. DeepSeek-R1 distilled Qwen/Llama models). Small distilled models can run locally or on free tiers, but may inherit verbose "overthinking".

### Modern architectures & efficiency

**T8. In a sparse Mixture-of-Experts model, what is the difference between total and active parameters?**  
Total parameters include all experts and determine memory needed to load the model. Active parameters are those used per token (routed experts plus shared parts) and drive most of the compute. Names like `30B-A3B` indicate ~30B total and ~3B active.

**T9. Why can an MoE model be fast but still need lots of memory?**  
Only a few experts run per token, so compute is low, but every expert must be stored, so memory depends on total parameters.

**T10. Compare MHA, GQA, MQA and MLA in terms of KV cache.**  
MHA stores separate K/V per query head (largest). GQA shares K/V across groups of query heads. MQA uses one K/V head. MLA stores a compressed latent vector (plus a small RoPE component) per token instead of full K and V, greatly reducing cache size.

**T11. Write the KV-cache memory formula.**  
$M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot S \cdot B \cdot b$, where $L$ is layers, $n_{\text{kv}}$ KV heads, $S$ cached tokens, $B$ batch/concurrent sequences and $b$ bytes per element. The 2 counts keys and values.

**T12. What is a hybrid linear-attention / SSM model?**  
A model that mixes mostly linear-attention or state-space (recurrent, fixed-size state) layers with some full-attention layers. Linear/SSM layers make long contexts cheaper; the remaining full-attention layers preserve precise recall. Example: Qwen3-Next / Qwen3.5 combine Gated DeltaNet layers with full attention in about a 3:1 ratio.

**T13. What problem do RoPE scaling methods like YaRN solve?**  
Models using rotary position embeddings degrade beyond the context lengths seen in training. Position interpolation and YaRN rescale positions/frequencies (YaRN also adjusts attention temperature) so the model can handle longer contexts with limited further training.

**T14. Does a 1M-token context window mean you should put everything into the prompt?**  
No. Effective use of context can be weaker than the advertised length (e.g. "lost in the middle"), and long prompts raise prefill latency, cost and KV-cache memory. Retrieval and context engineering are often cheaper and more accurate.

**T15. Compare FP8, MXFP4/NVFP4 and INT4 quantization.**  
FP8 (8-bit floating point) is common for datacenter inference with near-BF16 quality. MXFP4 and NVFP4 are 4-bit floating-point formats with shared block scales (gpt-oss was released with MXFP4 MoE weights; NVFP4 targets newer NVIDIA GPUs). INT4 methods such as AWQ, GPTQ, bitsandbytes NF4 and GGUF Q4 are widely used for local and GPU serving.

**T16. What are Diffusion Transformers and rectified flow?**  
DiT replaces the U-Net backbone of diffusion models with a transformer over latent patches, which scales well. Rectified flow / flow matching trains approximately straight paths from noise to data, which can reduce the number of sampling steps. Many modern open image/video generators use these ideas.

**T17. What is a native multimodal or "omni" model?**  
A model trained jointly on multiple modalities (text, images, audio, sometimes video) rather than bolting on a separate encoder; omni models can also output speech. This enables unified document/screenshot/audio understanding and speech-to-speech agents.

### Modern inference & serving

**T18. What is continuous batching?**  
The scheduler adds new requests to the running batch as soon as other sequences finish, instead of waiting for a whole fixed batch. It improves GPU utilization and throughput.

**T19. What problem does PagedAttention solve?**  
KV-cache memory fragmentation. By storing the cache in fixed-size blocks allocated on demand (like OS paging), vLLM avoids reserving contiguous memory for each sequence's maximum length, allowing more concurrent sequences.

**T20. What is RadixAttention in SGLang?**  
A prefix-caching mechanism that stores cached KV prefixes in a radix tree and reuses the longest shared prefix across requests, which helps multi-turn chats, few-shot prompts and agent workloads with repeated prefixes.

**T21. Prefill vs decode: which is compute-bound and which is memory-bound?**  
Prefill processes the prompt in parallel and is mostly compute-bound (drives TTFT). Decode generates one token at a time and is mostly memory-bandwidth-bound (drives inter-token latency).

**T22. What is disaggregated prefill/decode serving?**  
Running prefill and decode on separate worker pools and transferring the KV cache between them, so each phase can be optimized and scaled independently. It adds transfer overhead and complexity, so it targets large deployments.

**T23. How does speculative decoding work, and does it change outputs?**  
A draft (small model, EAGLE head, MTP heads or n-grams) proposes $k$ tokens; the target model verifies them in one forward pass, accepts the matching prefix and adds one corrected/bonus token. With standard rejection sampling the output distribution matches the target model.

**T24. What is the expected tokens per step in speculative decoding?**  
With independent acceptance probability $\alpha$ and $k$ draft tokens: $(1 - \alpha^{k+1}) / (1 - \alpha)$. Higher acceptance and suitable $k$ give more tokens per target pass; gains shrink at high batch sizes.

**T25. How does a prompt prefix affect cost when prompt caching is available?**  
If a fraction $h$ of $T$ prompt tokens is cached and cached tokens cost a factor $d$ of the input price, input cost is $T(1-h)p_{\text{in}} + Th\,d\,p_{\text{in}}$. Put stable instructions, tools and documents first and the variable question last to maximize $h$.

**T26. JSON mode vs structured outputs vs grammar-guided decoding?**  
JSON mode guarantees syntactic JSON but not your schema. Structured outputs constrain decoding to a JSON Schema. Grammar-guided decoding uses a grammar or regex to mask illegal tokens at each step, supporting custom formats. None guarantee that the content is semantically correct.

**T27. Which serving engine would you choose?**  
Ollama for easy local use; llama.cpp for CPU/GGUF; vLLM for high-throughput GPU serving with broad support; SGLang for heavy prefix reuse and fast structured generation; Groq or Hugging Face Inference Providers when you have no GPU and want hosted open-weight models.

### Context engineering, protocols, post-training, evaluation & guardrails

**T28. Context engineering vs prompt engineering?**  
Prompt engineering is about wording a single instruction. Context engineering manages everything in the context window across calls — instructions, tools, retrieved docs, memory, history and tool results — selecting, compressing, ordering and isolating information.

**T29. Explain write, select, compress and isolate for agent context.**  
Write: store information outside the window (notes, memory). Select: bring in only relevant memories, documents or tools. Compress: summarize or trim old turns and tool outputs. Isolate: use separate contexts (e.g. sub-agents) that return short results.

**T30. MCP vs A2A?**  
MCP standardizes how an AI application connects to tools, data and prompts (agent ↔ tools). A2A standardizes communication between agents (agent ↔ agent), including discovery via agent cards and task exchange. They are complementary.

**T31. DPO vs RLHF?**  
RLHF trains a reward model from preferences and optimizes with RL. DPO directly optimizes the policy on (prompt, chosen, rejected) pairs with a classification-style loss relative to a reference model, avoiding a separate reward model and RL loop.

**T32. What is DoRA?**  
Weight-Decomposed Low-Rank Adaptation: it decomposes pre-trained weights into magnitude and direction and applies LoRA to the direction component, often getting closer to full fine-tuning quality than plain LoRA.

**T33. When should you use programmatic evaluation instead of LLM-as-a-judge?**  
Whenever outputs are checkable: exact answers, unit tests, schema validity. Use judges for open-ended quality, and calibrate them against human labels because of position, verbosity and self-preference biases.

**T34. How do you reduce LLM-as-a-judge bias?**  
Use clear rubrics, ask for reasoning before scores, randomize answer order in pairwise comparisons, compare against human labels, and use multiple judges or repeated runs when stakes are high.

**T35. What is indirect prompt injection and how do you defend against it?**  
Malicious instructions hidden in content the app reads (documents, web pages, emails, tool results). Defenses: treat external content as untrusted data with delimiters, input/output guards, least-privilege tools, argument validation, human approval for irreversible actions, and injection test cases in evaluation.

### Latest-trends Spot the Bug scenarios

**S53. MoE memory estimated from active parameters.**  
*Bug:* Planning GPU memory for a `30B-A3B` MoE as if it were a 3B dense model.  
*Why it breaks:* All experts must be loaded, so memory depends on the ~30B total parameters.  
*Fix:* Size weight memory from total parameters (and account for KV cache and overhead).

**S54. KV cache computed with query heads for a GQA model.**  
*Bug:* Using the number of query heads as $n_{\text{kv}}$ for a grouped-query model.  
*Why it breaks:* KV cache is overestimated by $n_q / n_{\text{kv}}$, leading to wrong capacity plans.  
*Fix:* Use the model's `num_key_value_heads`; for MLA use the latent dimensions.

**S55. Variable content placed before the shared prefix.**  
*Bug:* A RAG prompt puts the user question and timestamp before the long static instructions and documents.  
*Why it breaks:* Prefix caching cannot reuse anything after the first differing token, so every request recomputes the long prefix.  
*Fix:* Put static content first and variable content last.

**S56. GRPO advantages computed across different prompts.**  
*Bug:* Normalizing rewards over a batch of different prompts instead of within each prompt's group.  
*Why it breaks:* Easy prompts dominate; advantages no longer measure relative quality for the same prompt.  
*Fix:* Compute mean and standard deviation within the group sampled for each prompt.

**S57. Speculative decoding expected to speed up a saturated server.**  
*Bug:* Enabling speculative decoding on a server already running at very high batch sizes and expecting large gains.  
*Why it breaks:* The GPU is already compute-saturated, so verifying extra draft tokens costs real capacity.  
*Fix:* Use speculative decoding mainly for latency-sensitive, low-batch serving and benchmark both settings.

**S58. Trusting JSON mode to enforce a schema.**  
*Bug:* Using JSON mode and assuming fields and types match the application's schema.  
*Why it breaks:* JSON mode guarantees valid JSON syntax, not the required keys or types.  
*Fix:* Use JSON Schema structured outputs or validate with Pydantic and retry on failure.

**S59. Retrieved documents concatenated as instructions.**  
*Bug:* A RAG app inserts retrieved web text directly into the system prompt without labeling.  
*Why it breaks:* Injected instructions in a page can be followed as if they came from the developer.  
*Fix:* Delimit and label retrieved content as untrusted data, add guardrails, and restrict tool permissions.

**S60. Pairwise judge always shown the new model first.**  
*Bug:* In A/B evaluation the candidate answer is always presented as Answer A.  
*Why it breaks:* Position bias can systematically favour one side.  
*Fix:* Randomize or swap order and average results; calibrate against human labels.

**S61. Reasoning model used for bulk classification.**  
*Bug:* Sending millions of simple classification requests to a high-effort reasoning model.  
*Why it breaks:* Long reasoning traces add latency and output-token cost without improving easy labels.  
*Fix:* Use low reasoning effort or a small instruct model; reserve high-effort reasoning for hard cases.

🧪 Pick three scenarios, reproduce them in a small script, and write root cause → fix.

**Back to:** [README](README.md) · [Important Questions](IMPORTANT-QUESTIONS.md)
