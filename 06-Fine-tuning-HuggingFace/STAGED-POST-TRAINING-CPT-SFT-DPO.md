# Staged Post-Training: Continued Pre-training, Instruction SFT and DPO

> Inspired by Sunny Savita's [Full-Stack GenAI Bootcamp](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0), especially [Class 21 (continued pre-training)](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-21-06-Jun-2026-non-instrcution-ft), [Class 23 (preference alignment)](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-23-13-Jun-2026-Preference-Alignment), [Class 24 (Unsloth)](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-24-14-Jun-2026-Finetuning-with-unsloth), [Class 25 (vision fine-tuning)](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-25-20-Jun-2026-Multimodel-Finetuning) and [Class 28 (reward model + PPO)](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-28-28-June-2026-RLHF-DPO). The explanations and code here are original; the bootcamp has no license, so its notebooks are linked rather than copied.

Hands-on companion: [Starter 10](../starter-templates/10_staged_finetuning_cpt_sft_dpo.py). Background theory: [Modern post-training](../02-LangChain-Basics/CONTEXT-ENGINEERING-AND-MODERN-POST-TRAINING.md#3-modern-post-training) and [QLoRA fine-tuning](FINE-TUNING-QLORA-AND-CLASSIFICATION.md).

## 1. The three stages

| Stage | Data | Objective | What changes |
|-------|------|-----------|--------------|
| 1. Continued pre-training (domain-adaptive) | Raw domain text, no labels | Next-token prediction on domain text | Vocabulary usage, style and domain knowledge |
| 2. Instruction SFT | Prompt + completion pairs | Next-token prediction, usually on the completion only | Following instructions and answer format |
| 3. DPO | Prompt + chosen + rejected | Prefer the chosen answer over the rejected one, staying near a reference model | Tone, helpfulness, refusal behaviour |

Order matters: domain adaptation first, then instruction following, then preferences. Each stage starts from the previous stage's weights (or its LoRA adapter).

## 2. Current TRL 1.x API used by Starter 10

- `SFTTrainer(model=..., args=SFTConfig(...), train_dataset=..., processing_class=tokenizer, peft_config=...)`
- `SFTConfig(max_length=..., dataset_text_field="text")` for raw text. `max_length` is the current name; older notebooks used `max_seq_length`.
- `SFTConfig(completion_only_loss=True)` with prompt/completion data so the prompt tokens are not trained on.
- `DPOTrainer(model=..., args=DPOConfig(beta=0.1, max_length=...), train_dataset=..., processing_class=tokenizer)`. With a PEFT model, DPO uses the adapter-disabled model as the reference, so no second model copy is needed.

```python
from trl import SFTConfig, SFTTrainer

args = SFTConfig(
    output_dir="sft",
    max_length=128,
    completion_only_loss=True,
    learning_rate=2e-4,
    report_to="none",
)
trainer = SFTTrainer(model=model, args=args, train_dataset=sft_dataset, processing_class=tokenizer)
trainer.train()
```

## 3. Run it

```bash
# Offline CPU smoke run: tiny random model, no downloads, checks all three stages
uv run --extra finetune python starter-templates/10_staged_finetuning_cpt_sft_dpo.py --self-test

# Show the stage plan and dataset columns
uv run --extra finetune python starter-templates/10_staged_finetuning_cpt_sft_dpo.py --dry-run

# Real run on a small, non-gated open model (GPU recommended)
uv run --extra finetune python starter-templates/10_staged_finetuning_cpt_sft_dpo.py --train --model HuggingFaceTB/SmolLM2-135M
```

The offline run trains a randomly initialised tiny GPT-2 with LoRA for a few steps. It checks that the pipeline, dataset formats and adapter saving work; it does not produce a useful model.

## 4. Model choice

- Default real model: [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), small and not gated, so it can run on CPU for a smoke test.
- Larger small models such as [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) are also non-gated and work with the same trainer code; pass `--model`.
- Check the LoRA `target_modules` for the architecture you choose. Starter 10 uses `q_proj`, `k_proj`, `v_proj` and `o_proj` for the real run.

## 5. Unsloth (optional)

Unsloth is a faster, lower-memory training library often used on free Colab GPUs. It is optional: the PEFT + TRL path above teaches the same stages. If you use it, install the current release in a separate environment, because it pins its own `transformers`/`trl` versions that may differ from this repo's pins.

## 6. Optional extensions

- **Vision fine-tuning** ([Class 25](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-25-20-Jun-2026-Multimodel-Finetuning)): the same LoRA idea applied to a vision-language model, with image + instruction + answer examples. Needs a GPU and a multimodal collator. Not included in Starter 10.
- **Reward model + PPO** ([Class 28](https://github.com/sunnysavita10/Full-Stack-GenAI-Bootcamp-1.0/tree/main/Class-28-28-June-2026-RLHF-DPO)): classic RLHF trains a reward model on preference pairs, then optimises the policy with PPO and a KL penalty. DPO reaches a similar goal without the RL loop and is the simpler starting point. In current TRL, PPO lives under `trl.experimental.ppo`.

## 7. Checks after each stage

1. Compare generations on a fixed prompt set before and after each stage.
2. For continued pre-training, watch for forgetting: test a few general prompts, not only domain prompts.
3. For DPO, check reward margin and accuracy logged by the trainer, and look for shorter or evasive answers.
4. Keep a held-out split; tiny toy data overfits quickly.
