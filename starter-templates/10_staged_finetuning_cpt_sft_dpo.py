"""
Starter 10 - Staged post-training: continued pre-training -> instruction SFT -> DPO.

Inspired by the fine-tuning sequence in Sunny Savita's Full-Stack GenAI Bootcamp
(Classes 21-24: domain-adaptive continued pre-training, instruction tuning,
preference alignment, Unsloth). Independent implementation using current TRL 1.x
trainer APIs (SFTTrainer/SFTConfig and DPOTrainer/DPOConfig with max_length and
processing_class).

Stages:
  1. Continued pre-training on raw domain text (causal LM, LoRA)
  2. Instruction SFT on prompt/completion pairs (loss on the completion only)
  3. DPO on prompt/chosen/rejected preference pairs

Default mode is an offline CPU smoke run: a randomly initialised tiny GPT-2 with a
word-level tokenizer trained on the built-in toy data, no downloads, no GPU.
--train runs the same three stages on a small non-gated open model
(default HuggingFaceTB/SmolLM2-135M) and needs the model weights (downloaded once)
and ideally a GPU. Unsloth is optional and not required.

Usage (from the repo root):
    uv run --extra finetune python starter-templates/10_staged_finetuning_cpt_sft_dpo.py --self-test
    uv run --extra finetune python starter-templates/10_staged_finetuning_cpt_sft_dpo.py --dry-run
    uv run --extra finetune python starter-templates/10_staged_finetuning_cpt_sft_dpo.py --train --model HuggingFaceTB/SmolLM2-135M
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

# Toy data written for this starter. Replace with your own domain data for real runs.
DOMAIN_TEXTS = [
    "The employee probation period is six months.",
    "Employees receive twenty paid leaves per year after completing probation.",
    "Travel reimbursement requests must be submitted within thirty days.",
    "Home office equipment is reimbursed up to five hundred dollars.",
    "Expense reports need a receipt for every item above twenty dollars.",
    "Remote work requests are approved by the team manager.",
]
INSTRUCTIONS = [
    ("How long is the probation period?", "The probation period is six months."),
    ("How many paid leaves do employees get?", "Employees receive twenty paid leaves per year after probation."),
    ("When are travel claims due?", "Travel reimbursement requests must be submitted within thirty days."),
    ("How much can I claim for home office equipment?", "Home office equipment is reimbursed up to five hundred dollars."),
]
PREFERENCES = [
    ("How long is the probation period?", "The probation period is six months.", "I am not sure, maybe a few weeks."),
    ("When are travel claims due?", "Travel reimbursement requests are due within thirty days.", "Whenever you like."),
    ("Who approves remote work?", "The team manager approves remote work requests.", "Nobody approves it."),
    ("How many paid leaves are there?", "Twenty paid leaves per year after probation.", "There are no paid leaves."),
]

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M"


def build_datasets(chat_format: bool):
    """Return (continued-pretraining, instruction SFT, preference) datasets.

    chat_format=True uses conversational prompt/completion messages, which lets
    SFTConfig(completion_only_loss=True) mask the prompt. The tiny offline model has
    no chat template, so it uses plain prompt/completion strings instead.
    """
    from datasets import Dataset

    cpt = Dataset.from_dict({"text": DOMAIN_TEXTS})
    if chat_format:
        sft = Dataset.from_list([
            {"prompt": [{"role": "user", "content": q}], "completion": [{"role": "assistant", "content": a}]}
            for q, a in INSTRUCTIONS
        ])
        dpo = Dataset.from_list([
            {"prompt": [{"role": "user", "content": q}],
             "chosen": [{"role": "assistant", "content": c}],
             "rejected": [{"role": "assistant", "content": r}]}
            for q, c, r in PREFERENCES
        ])
    else:
        sft = Dataset.from_dict({
            "prompt": [f"Question: {q}\nAnswer:" for q, _ in INSTRUCTIONS],
            "completion": [f" {a}" for _, a in INSTRUCTIONS],
        })
        dpo = Dataset.from_dict({
            "prompt": [f"Question: {q}\nAnswer:" for q, _, _ in PREFERENCES],
            "chosen": [f" {c}" for _, c, _ in PREFERENCES],
            "rejected": [f" {r}" for _, _, r in PREFERENCES],
        })
    return cpt, sft, dpo


def tiny_model_and_tokenizer():
    """Random tiny GPT-2 plus a word-level tokenizer built from the toy data."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    corpus = DOMAIN_TEXTS + [x for row in INSTRUCTIONS + PREFERENCES for x in row] + ["Question: Answer:"]
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(corpus, trainers.WordLevelTrainer(special_tokens=["<unk>", "<pad>", "<eos>"]))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    config = GPT2Config(
        vocab_size=len(tokenizer), n_positions=128, n_embd=32, n_layer=2, n_head=2,
        bos_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    return GPT2LMHeadModel(config), tokenizer


def lora_config(target_modules):
    from peft import LoraConfig
    return LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM", target_modules=target_modules)


def run_stages(model, tokenizer, out_dir: Path, chat_format: bool, steps: int, targets, log=print) -> dict:
    """Run CPT, SFT and DPO in order, carrying the adapter forward. Returns final losses."""
    from peft import PeftModel
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    cpt_ds, sft_ds, dpo_ds = build_datasets(chat_format)
    common = dict(report_to="none", use_cpu=not _cuda(), save_strategy="no", logging_steps=1,
                  per_device_train_batch_size=2, max_length=128, seed=3)
    losses = {}

    log("Stage 1/3: continued pre-training on raw domain text")
    cpt_args = SFTConfig(output_dir=str(out_dir / "cpt"), max_steps=steps, learning_rate=5e-4,
                         dataset_text_field="text", **common)
    cpt = SFTTrainer(model=model, args=cpt_args, train_dataset=cpt_ds, processing_class=tokenizer,
                     peft_config=lora_config(targets))
    losses["cpt"] = cpt.train().training_loss
    model = cpt.model

    log("Stage 2/3: instruction SFT (completion-only loss)")
    sft_args = SFTConfig(output_dir=str(out_dir / "sft"), max_steps=steps, learning_rate=2e-4,
                         completion_only_loss=True, **common)
    sft = SFTTrainer(model=model, args=sft_args, train_dataset=sft_ds, processing_class=tokenizer)
    losses["sft"] = sft.train().training_loss
    model = sft.model

    log("Stage 3/3: DPO preference tuning")
    dpo_args = DPOConfig(output_dir=str(out_dir / "dpo"), max_steps=steps, learning_rate=5e-5, beta=0.1, **common)
    dpo = DPOTrainer(model=model, args=dpo_args, train_dataset=dpo_ds, processing_class=tokenizer)
    losses["dpo"] = dpo.train().training_loss
    model = dpo.model

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    losses["adapter_dir"] = str(adapter_dir)
    losses["is_peft"] = isinstance(model, PeftModel)
    return losses


def _cuda() -> bool:
    import torch
    return torch.cuda.is_available()


def describe_plan(model_name: str) -> None:
    cpt, sft, dpo = build_datasets(chat_format=True)
    print(f"Model: {model_name} (small, non-gated, open weights)")
    print(f"Stage 1 continued pre-training: {len(cpt)} raw texts, column {cpt.column_names}")
    print(f"Stage 2 instruction SFT:        {len(sft)} examples, columns {sft.column_names}, completion-only loss")
    print(f"Stage 3 DPO:                    {len(dpo)} pairs, columns {dpo.column_names}")
    print("LoRA adapters are trained at every stage; with PEFT, DPO uses the adapter-disabled model as reference.")
    print("Optional: Unsloth can replace the model loading step on a free Colab GPU; it is not required.")


def self_test() -> int:
    import math
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    failures = 0

    def check(name, ok, detail=""):
        nonlocal failures
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))

    cpt, sft, dpo = build_datasets(chat_format=False)
    check("continued pre-training data is raw text", cpt.column_names == ["text"] and len(cpt) == len(DOMAIN_TEXTS))
    check("SFT data has prompt and completion", sft.column_names == ["prompt", "completion"])
    check("DPO data has prompt, chosen and rejected", dpo.column_names == ["prompt", "chosen", "rejected"])

    with tempfile.TemporaryDirectory() as tmp:
        model, tokenizer = tiny_model_and_tokenizer()
        losses = run_stages(model, tokenizer, Path(tmp), chat_format=False, steps=3, targets=["c_attn"],
                            log=lambda m: None)
        for stage in ("cpt", "sft", "dpo"):
            value = losses[stage]
            check(f"{stage} stage finished with a finite loss", isinstance(value, float) and math.isfinite(value),
                  f"loss {value:.4f}")
        saved = sorted(p.name for p in Path(losses["adapter_dir"]).iterdir())
        check("LoRA adapter saved after the three stages", "adapter_config.json" in saved, ", ".join(saved))
        check("final model is a PEFT model", losses["is_peft"])
    print("ALL OFFLINE TESTS PASSED" if not failures else f"{failures} CHECK(S) FAILED")
    return 1 if failures else 0


def train_real(model_name: str, out_dir: Path, steps: int) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)
    losses = run_stages(model, tokenizer, out_dir, chat_format=True, steps=steps,
                        targets=["q_proj", "k_proj", "v_proj", "o_proj"])
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in losses.items()})


def main() -> int:
    p = argparse.ArgumentParser(description="Staged continued pre-training, SFT and DPO")
    p.add_argument("--self-test", action="store_true", help="offline CPU smoke run on a tiny random model")
    p.add_argument("--dry-run", action="store_true", help="print the stage plan without training")
    p.add_argument("--train", action="store_true", help="train the three stages on a real small open model")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--output", type=Path, default=Path("staged_finetune_out"))
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if args.train:
        train_real(args.model, args.output, args.steps)
        return 0
    describe_plan(args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
