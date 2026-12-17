"""B2: Supervised Fine-Tuning (SFT) LoRA runner on approved preferred answers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import atomic_publish_adapter, load_trainable_qlora, write_manifest


def run_sft(
    *,
    model_path: str,
    train_examples: list[dict[str, str]],
    output_dir: Path,
    load_in_4bit: bool = True,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    learning_rate: float = 1e-5,
    max_steps: int = 5,
    gradient_accumulation_steps: int = 4,
    max_length: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Run SFT LoRA on `(prompt, response)` pairs and publish adapter atomically."""
    if not train_examples:
        raise ValueError("SFT requires at least 1 training example")

    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments

    torch.manual_seed(seed)
    model, tokenizer, targets = load_trainable_qlora(
        model_path=model_path,
        load_in_4bit=load_in_4bit,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )

    def _tokenize(ex: dict[str, str]) -> dict[str, Any]:
        full = f"USER: {ex['prompt']}\nASSISTANT: {ex['response']}"
        enc = tokenizer(full, truncation=True, max_length=max_length, padding="max_length")
        enc["labels"] = list(enc["input_ids"])
        return enc

    ds = Dataset.from_list([_tokenize(ex) for ex in train_examples])
    staging = output_dir.parent / f"{output_dir.name}_staging"
    staging.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(staging / "trainer"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        max_steps=max_steps,
        logging_steps=1,
        save_strategy="no",
        bf16=torch.cuda.is_available(),
        fp16=False,
        seed=seed,
        report_to=[],
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds)
    train_res = trainer.train()

    model.save_pretrained(str(staging))
    tokenizer.save_pretrained(str(staging))
    metrics = dict(train_res.metrics)
    write_manifest(
        staging,
        {
            "method": "sft",
            "model_path": model_path,
            "target_modules": targets,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "max_steps": max_steps,
            "learning_rate": learning_rate,
            "seed": seed,
            "metrics": metrics,
        },
    )
    digest = atomic_publish_adapter(staging, output_dir)
    return {"method": "sft", "artifact_path": str(output_dir), "adapter_hash": digest, "metrics": metrics}
