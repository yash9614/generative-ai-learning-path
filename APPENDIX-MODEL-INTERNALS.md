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
