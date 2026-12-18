# Fine-Tuning: QLoRA on Llama 2 & Fine-Tuned Classification

> Source inspiration: `generative-ai-mastery/Materials/Llama2 fine-tuning/` (`Fine_tune_Llama_2.ipynb`, `Fine_Tune_Model_Test.ipynb`) and `OpenAI/Fine_tuned_classification.ipynb` from [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/generative-ai-mastery/Materials).

---

## 1. Why Parameter-Efficient Fine-Tuning?

Full fine-tuning updates **all** weights and must also store optimizer states, gradients and activations — far more memory than the weights alone. The reference notes that a free Colab T4 (≈15 GB) can barely hold Llama-2-7B's weights, so full fine-tuning isn't feasible. **PEFT** methods such as **LoRA** and **QLoRA** train a small number of extra parameters instead.

| Method | Idea | Memory |
|--------|------|--------|
| Full fine-tuning | Update all parameters | Highest |
| **LoRA** | Freeze base model; train small low-rank matrices added to certain layers | Much lower (trainable params) |
| **QLoRA** | LoRA on top of a **4-bit quantized** frozen base model | Lowest — fits large models on modest GPUs |

---

## 2. QLoRA Recipe (from the reference)

**Stack:** `transformers`, `datasets`, `peft`, `trl` (`SFTTrainer`), `bitsandbytes`, `accelerate`.

**Data:** instruction dataset formatted with the Llama 2 chat template (`mlabonne/guanaco-llama2-1k`, 1,000 samples). Template: optional system prompt, user instruction inside `[INST] ... [/INST]`, then the answer. Base (non-chat) models don't require a specific template.

```python
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig
from trl import SFTTrainer

model_name = "NousResearch/Llama-2-7b-chat-hf"
dataset = load_dataset("mlabonne/guanaco-llama2-1k", split="train")

# 4-bit quantization of the frozen base model
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",          # NF4 suits normally distributed weights
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=False,    # nested quantization saves a bit more memory
)
model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_config, device_map={"": 0})
model.config.use_cache = False

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

peft_config = LoraConfig(
    r=64,                # LoRA rank
    lora_alpha=16,       # scaling
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM",
)

args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=1,
    gradient_checkpointing=True,     # saves memory, slower
    optim="paged_adamw_32bit",
    learning_rate=2e-4,
    weight_decay=0.001,
    max_grad_norm=0.3,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    group_by_length=True,            # batch similar lengths: faster, less padding
    logging_steps=25,
    report_to="tensorboard",
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    dataset_text_field="text",
    tokenizer=tokenizer,
    args=args,
    packing=False,
)
trainer.train()
trainer.model.save_pretrained("Llama-2-7b-chat-finetune")   # saves LoRA adapter only
```

> `SFTTrainer` arguments changed across `trl` versions (e.g. `tokenizer` → `processing_class`, dataset options moved into `SFTConfig`). Check the docs for your installed version.

### Key hyperparameters
| Parameter | Role |
|-----------|------|
| `r` (rank) | Size of LoRA matrices — higher = more capacity, more parameters |
| `lora_alpha` | Scales the LoRA update |
| `lora_dropout` | Regularization on LoRA layers |
| `gradient_accumulation_steps` | Simulate a larger batch with less memory |
| `gradient_checkpointing` | Recompute activations to save memory |
| `paged_adamw_32bit` | Optimizer that pages memory to avoid OOM spikes |

### Merge and publish
```python
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16,
                                                  low_cpu_mem_usage=True, device_map={"": 0})
model = PeftModel.from_pretrained(base_model, "Llama-2-7b-chat-finetune")
model = model.merge_and_unload()       # merge adapters into base weights
model.push_to_hub("<your-username>/Llama-2-7b-chat-finetune")
tokenizer.push_to_hub("<your-username>/Llama-2-7b-chat-finetune")
```
Merging is optional: you can also load the base model + adapter at inference. Merge from a non-quantized base for best quality.

### Test
```python
from transformers import pipeline, AutoTokenizer
model_id = "<your-username>/Llama-2-7b-chat-finetune"
tok = AutoTokenizer.from_pretrained(model_id)
pipe = pipeline("text-generation", model=model_id, tokenizer=tok, device_map="auto")
out = pipe("<s>[INST] What is a large language model? [/INST]", max_length=200, do_sample=True, top_k=10)
print(out[0]["generated_text"])
```
Always format inference prompts with the **same template** used in training. Compare outputs before vs after fine-tuning on held-out prompts.

---

## 3. Fine-Tuned Classification (OpenAI example)

The reference fine-tunes a small model to classify newsgroup posts as **baseball** or **hockey** (20 Newsgroups dataset, ~1,197 examples).

Steps:
1. Build a dataset with `prompt` (the text) and `completion` (the class label); save as **JSONL**.
2. Prepare data (the older CLI suggested separators, whitespace prefixes, train/validation split).
3. Train; track validation accuracy (the reference reports ~99.6%).
4. Inference: append the **same separator** (`\n\n###\n\n`) used in training, `temperature=0`, `max_tokens=1`, and optionally request `logprobs` to see class probabilities.
5. Check **generalization**: a model trained on mailing-list emails also classified sports tweets.

```jsonl
{"prompt": "...email text...", "completion": " baseball"}
{"prompt": "...email text...", "completion": " hockey"}
```

> The legacy fine-tuning API and `ada` base models are deprecated. The modern approach is the fine-tuning API with chat-format data (`messages` with `user`/`assistant` roles) on supported current models — check current provider docs. Often a good prompt with a strong model, or embeddings + a classifier, is enough.

---

## 4. Fine-Tuning vs RAG vs Prompting (recap)

| Need | Prefer |
|------|--------|
| Change style, format, tone, task behaviour | Fine-tuning |
| Add or update factual/domain knowledge, cite sources | RAG |
| Quick experiments, small behaviour tweaks | Prompting / few-shot |

---

## Practice
1. Run the QLoRA notebook on Colab; log training loss in TensorBoard.
2. Change `r` and compare training time and output quality.
3. Merge adapters, push to the Hub (private), and test with the Llama 2 template.

## Important Questions
See [IMPORTANT-QUESTIONS.md → Open models & fine-tuning](../IMPORTANT-QUESTIONS.md#12-open-models-quantization--fine-tuning).

**Back to:** [06-Fine-tuning-HuggingFace](README.md)
