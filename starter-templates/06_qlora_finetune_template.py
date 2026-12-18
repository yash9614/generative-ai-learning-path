"""
Starter 06 - QLoRA supervised fine-tuning template (config-driven).

Adapted from generative-ai-mastery/Materials/Llama2 fine-tuning/Fine_tune_Llama_2.ipynb.
Needs a CUDA GPU. Library APIs (especially trl) change between versions; pin versions
from a working environment and check the docs if an argument name differs.

Usage:
    pip install torch transformers datasets accelerate peft trl bitsandbytes tensorboard
    huggingface-cli login          # for gated models
    python 06_qlora_finetune_template.py            # train + save adapters
    python 06_qlora_finetune_template.py --merge    # also merge adapters into an FP16 base
"""
from __future__ import annotations

import argparse

# ---------------- Configuration (reference values) ----------------
MODEL_NAME = "NousResearch/Llama-2-7b-chat-hf"
DATASET_NAME = "mlabonne/guanaco-llama2-1k"   # already formatted with the Llama 2 chat template
ADAPTER_DIR = "./qlora-adapter"
MERGED_DIR = "./qlora-merged"

LORA_R = 64
LORA_ALPHA = 16
LORA_DROPOUT = 0.1
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

EPOCHS = 1
BATCH_SIZE = 4
GRAD_ACCUM = 1
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 1024
# ------------------------------------------------------------------


def train() -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
    from trl import SFTTrainer

    dataset = load_dataset(DATASET_NAME, split="train")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=False,
    )
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=bnb_config, device_map={"": 0})
    model.config.use_cache = False  # KV cache conflicts with gradient checkpointing

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    peft_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )

    args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        gradient_checkpointing=True,
        optim="paged_adamw_32bit",
        learning_rate=LEARNING_RATE,
        weight_decay=0.001,
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        group_by_length=True,
        logging_steps=25,
        save_strategy="epoch",
        report_to="tensorboard",
    )

    trainer_kwargs = dict(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        args=args,
    )
    # trl renamed/moved some arguments across versions; try the common variants.
    try:
        trainer = SFTTrainer(**trainer_kwargs, processing_class=tokenizer,
                             dataset_text_field="text", max_seq_length=MAX_SEQ_LENGTH)
    except TypeError:
        trainer = SFTTrainer(**trainer_kwargs, tokenizer=tokenizer,
                             dataset_text_field="text", max_seq_length=MAX_SEQ_LENGTH)

    trainer.train()
    trainer.model.save_pretrained(ADAPTER_DIR)  # saves LoRA adapter only
    tokenizer.save_pretrained(ADAPTER_DIR)
    print(f"Saved LoRA adapter to {ADAPTER_DIR}")


def merge() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map={"": 0}
    )
    merged = PeftModel.from_pretrained(base, ADAPTER_DIR).merge_and_unload()
    merged.save_pretrained(MERGED_DIR)
    AutoTokenizer.from_pretrained(ADAPTER_DIR).save_pretrained(MERGED_DIR)
    print(f"Saved merged model to {MERGED_DIR}")


def smoke_test(model_dir: str, prompt: str = "What is a large language model?") -> None:
    """Generate with the Llama 2 chat template used during training."""
    from transformers import pipeline

    pipe = pipeline("text-generation", model=model_dir, device_map="auto")
    out = pipe(f"<s>[INST] {prompt} [/INST]", max_new_tokens=150, do_sample=False)
    print(out[0]["generated_text"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--merge", action="store_true", help="Merge adapters into FP16 base after training")
    parser.add_argument("--test", action="store_true", help="Run a smoke-test generation after training")
    a = parser.parse_args()

    train()
    if a.merge:
        merge()
    if a.test:
        smoke_test(MERGED_DIR if a.merge else MODEL_NAME)
