# 01 - Foundations

Before jumping into LangChain, understand the building blocks.

## Topics
- Text preprocessing (tokenization, stemming, lemmatization, stopwords)
- Bag of Words, TF-IDF, Word2Vec
- RNNs, LSTMs, Bidirectional RNNs
- Attention mechanism and Transformers
- Embeddings

## Transformer Intuition

For a focused walkthrough of Transformer intuition (self-attention, why attention, positional encoding, encoder/decoder ideas):

- **sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0** → `Class-09-19-Apr-Transformer-Intution`  
  Contains handwritten notes PDF and Notion notes PDF.  
  Follow with Class-10 (part 2) and later classes on self-attention / multi-head.

See also the class mapping in the companion agentic path: [SUNNYSAVITA-FULLSTACK-GENAI-BOOTCAMP.md](https://github.com/yash9614/agentic-ai-learning-path/blob/main/reference/SUNNYSAVITA-FULLSTACK-GENAI-BOOTCAMP.md).

## New: Tokenization & First LLM API Calls
**[TOKENIZATION-AND-LLM-APIS.md](TOKENIZATION-AND-LLM-APIS.md)** — hands-on notes adapted from the `full-stack-ai-with-python` reference (`01_tokenization`, `hello_world`, `image`):
- Tokenization with `tiktoken`: encode/decode, why token counts matter (cost, context window, RAG chunking)
- First chat completion with the OpenAI SDK, message roles, `.env` for keys
- Calling Gemini through its OpenAI-compatible endpoint, and the native `google-genai` SDK
- Multimodal input: sending an image with text to a vision model

**Important questions:** [IMPORTANT-QUESTIONS.md → Foundations](../IMPORTANT-QUESTIONS.md#1-foundations-tokenization-llm-apis-multimodal)

## New: OpenAI API Parameters & Multimodal APIs
**[OPENAI-API-PARAMETERS-AND-MULTIMODAL.md](OPENAI-API-PARAMETERS-AND-MULTIMODAL.md)** — adapted from the `generative-ai-mastery/Materials/OpenAI` reference:
- Chat completions vs legacy completions, multi-turn message lists
- Generation parameters: `temperature`, `top_p`, `max_tokens`, `n`, `logprobs`, `finish_reason`
- One model for many NLP tasks via prompting (sentiment, translation, language detection, code)
- Function calling: legacy `functions` vs modern `tools` (and why not to use `eval`)
- Whisper audio translation/transcription, and image generation

**Important questions:** [IMPORTANT-QUESTIONS.md → Foundations](../IMPORTANT-QUESTIONS.md#1-foundations-tokenization-llm-apis-multimodal)

## Responsible AI
Interview answers on [GenAI ethics](../IMPORTANT-QUESTIONS.md#1-foundations-tokenization-llm-apis-multimodal): section 1, **Q12** (overview) and **Q19–Q22** (reducing bias, protecting personal data, environmental impact, and copyright and intellectual property). For regulation, see [EU AI Act Essentials for GenAI Engineers](../05-Advanced-Projects/EU-AI-ACT-ESSENTIALS-FOR-GENAI.md).

## What to do
Review the classical NLP notebooks and PDFs from the original materials if you need a refresher.  
Focus on understanding **what embeddings are** and why vector similarity works — this is the foundation of RAG.  
Spend time on the Transformer intuition notes above so attention and multi-head concepts are clear before agents and RAG.

**Next:** Move to `02-LangChain-Basics`.

**Related practice:** [Flask upload & temp-file patterns](../05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md#3-flask-upload-mime-and-temp-file-patterns) · [Mock Interview Track A](../MOCK-INTERVIEWS-AND-RUBRICS.md#track-a--foundations--prompting-30-min)

## Latest GenAI Trends: Reasoning Models & Modern Architectures (December 2026)
**[REASONING-MODELS-AND-MODERN-ARCHITECTURES.md](REASONING-MODELS-AND-MODERN-ARCHITECTURES.md)** — reasoning models and test-time compute, RLVR and GRPO, reasoning distillation, sparse Mixture-of-Experts, KV-cache sizing with GQA/MQA/MLA, hybrid linear-attention/SSM models, long context (RoPE, YaRN, sparse attention), FP8/FP4/INT4 quantization, Diffusion Transformers and rectified flow, native multimodal/omni models, and a December 2026 open-weight landscape with Groq / Hugging Face / Ollama options.

**Important questions:** [Appendix: model-internals questions (was IMPORTANT-QUESTIONS.md §20)](../APPENDIX-MODEL-INTERNALS.md#reasoning-models--test-time-compute)

## Hands-on: Tiny Transformer from Scratch

[Starter 08](../starter-templates/08_tiny_transformer_from_scratch.py) builds a small encoder-decoder Transformer in PyTorch: positional encoding, multi-head attention, padding and causal masks, training and greedy decoding. It trains on a built-in toy dataset on CPU in under a minute.

```bash
uv run --extra finetune python starter-templates/08_tiny_transformer_from_scratch.py --self-test
```

Inspired by [Assignment-02](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Assignment-02-Understand-the-Transformer-code-from%20scratch) (also present as `Class-15-10-May-2026-Understand-LLM-SLM-MMLLM/updated_transformer_from_scratch_code.ipynb`) by Sunny Savita. The starter is an independent implementation and does not use the notebook's Colab paths.

## OpenAI Responses API vs Chat Completions
**[OPENAI-RESPONSES-API-VS-CHAT-COMPLETIONS.md](OPENAI-RESPONSES-API-VS-CHAT-COMPLETIONS.md)** — built-in tools, conversation state, structured outputs and migration.  
**Important questions:** [IMPORTANT-QUESTIONS.md](../IMPORTANT-QUESTIONS.md#openai-responses-api)
