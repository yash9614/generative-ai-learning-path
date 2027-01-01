# 06 - Fine-tuning & Hugging Face

Optional but powerful section.

## Topics
- Using Hugging Face Inference Endpoints with LangChain
- Fine-tuning smaller models (e.g., Gemma)
- When to fine-tune vs. when to use RAG

## New: Hugging Face Pipeline Basics
**[HF-PIPELINE-BASICS.md](HF-PIPELINE-BASICS.md)** — adapted from the `full-stack-ai-with-python/hf_basic` reference: running a multimodal `image-text-to-text` pipeline with `google/gemma-3-4b-it`, chat-format inputs with image + text parts, local vs hosted trade-offs.

**Important questions:** [IMPORTANT-QUESTIONS.md → Hugging Face](../IMPORTANT-QUESTIONS.md#7-hugging-face--fine-tuning)

## New: Open Models & Fine-Tuning Guides
Adapted from the `generative-ai-mastery/Materials` reference (HF + LangChain, Falcon, Llama 2, llama.cpp, QLoRA, fine-tuned classification):
- **[OPEN-MODELS-LOCAL-AND-QUANTIZED.md](OPEN-MODELS-LOCAL-AND-QUANTIZED.md)** — hosted HF inference vs local pipelines vs llama.cpp, generation parameters, quantization (GGML/GGUF, 8-bit/4-bit), chat templates, open-source RAG with local embeddings and LLMs
- **[FINE-TUNING-QLORA-AND-CLASSIFICATION.md](FINE-TUNING-QLORA-AND-CLASSIFICATION.md)** — PEFT, LoRA vs QLoRA, the QLoRA training recipe with `SFTTrainer`, merging adapters, fine-tuned classification with separators and logprobs

**Important questions:** [IMPORTANT-QUESTIONS.md → Open models & fine-tuning](../IMPORTANT-QUESTIONS.md#12-open-models-quantization--fine-tuning)

## Deep Dive (Iteration 2)
[FINE-TUNING-QLORA-AND-CLASSIFICATION.md → LoRA Configuration, Memory & Merging](FINE-TUNING-QLORA-AND-CLASSIFICATION.md#5-deep-dive-lora-configuration-memory--merging-iteration-2) — `target_modules`, `use_cache=False`, tokenizer padding, merging into an FP16 base, inference and evaluation gotchas; plus [classification details](FINE-TUNING-QLORA-AND-CLASSIFICATION.md#6-deep-dive-fine-tuned-classification-details-iteration-2) (JSONL, separators, logprobs → probabilities, chat-format fine-tuning data).

## Recommendation
Master RAG and agents first. Fine-tuning is useful when you need a model that consistently follows a specific style or domain format that prompting + RAG cannot achieve.

## Iteration 3
- [Starter 06 — QLoRA fine-tuning template](../starter-templates/06_qlora_finetune_template.py)
- [QLoRA training & merge diagram](../ARCHITECTURE-DIAGRAMS.md#8-qlora-training-and-merge-flow)
- [Hosted vs local HF pipelines, generation-parameter gotchas](../05-Advanced-Projects/MATERIALS-PROJECT-DEEP-DIVE.md#6-hosted-vs-local-hugging-face-models-in-langchain)
- [Mock Interview Track C](../MOCK-INTERVIEWS-AND-RUBRICS.md#track-c--open-models--fine-tuning-30-min)

## Latest GenAI Trends (December 2026)
- [Modern post-training: SFT, DPO, RLVR/GRPO, LoRA/QLoRA/DoRA](../02-LangChain-Basics/CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md#3-modern-post-training)
- [Quantization formats FP8 / MXFP4 / NVFP4 / INT4 and open-weight landscape](../01-Foundations/REASONING-MODELS-AND-MODERN-ARCHITECTURES.md#4-quantization-fp8-fp4-int4)
- [Reasoning models, RLVR and GRPO](../01-Foundations/REASONING-MODELS-AND-MODERN-ARCHITECTURES.md#2-reasoning-models-and-test-time-compute)

## Staged Post-Training (Bootcamp-Inspired)

- [STAGED-POST-TRAINING-CPT-SFT-DPO.md](STAGED-POST-TRAINING-CPT-SFT-DPO.md) — continued pre-training, instruction SFT and DPO with the current TRL 1.x API, model choice, optional Unsloth, and short notes on vision fine-tuning and PPO.
- [Starter 10](../starter-templates/10_staged_finetuning_cpt_sft_dpo.py) — offline CPU self-test, dry run, and a real run on `HuggingFaceTB/SmolLM2-135M`.

Inspired by Sunny Savita's bootcamp: [Class 23](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-23-13-Jun-2026-Preference-Alignment), [Class 24](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-24-14-Jun-2026-Finetuning-with-unsloth), [Class 25](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-25-20-Jun-2026-Multimodel-Finetuning) and [Class 28](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-28-28-June-2026-RLHF-DPO). The bootcamp has no license; link to it rather than copying its notebooks.
