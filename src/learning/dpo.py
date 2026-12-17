"""B3 / B4 / A3: Direct Preference Optimization (DPO) QLoRA runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import atomic_publish_adapter, load_trainable_qlora, write_manifest


def run_dpo(
    *,
    model_path: str,
    train_pairs: list[dict[str, str]],
    eval_pairs: list[dict[str, str]] | None = None,
    output_dir: Path,
    load_in_4bit: bool = True,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    beta: float = 0.1,
    learning_rate: float = 1e-5,
    max_steps: int = 5,
    gradient_accumulation_steps: int = 4,
    max_length: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Run offline DPO on `(prompt, chosen, rejected)` rows and publish adapter atomically."""
    if not train_pairs:
        raise ValueError("DPO requires at least 1 preference pair")

    import torch
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    torch.manual_seed(seed)
    model, tokenizer, targets = load_trainable_qlora(
        model_path=model_path,
        load_in_4bit=load_in_4bit,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )

    train_ds = Dataset.from_list(
        [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in train_pairs]
    )
    eval_ds = (
        Dataset.from_list(
            [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in eval_pairs]
        )
        if eval_pairs
        else None
    )

    staging = output_dir.parent / f"{output_dir.name}_staging"
    staging.mkdir(parents=True, exist_ok=True)

    dpo_cfg = DPOConfig(
        output_dir=str(staging / "trainer"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        beta=beta,
        max_steps=max_steps,
        max_length=max_length,
        logging_steps=1,
        save_strategy="no",
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=max(1, max_steps // 2) if eval_ds is not None else None,
        bf16=torch.cuda.is_available(),
        fp16=False,
        seed=seed,
        report_to=[],
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
    )
    train_res = trainer.train()
    metrics = dict(train_res.metrics)

    model.save_pretrained(str(staging))
    tokenizer.save_pretrained(str(staging))
    write_manifest(
        staging,
        {
            "method": "dpo",
            "model_path": model_path,
            "target_modules": targets,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "beta": beta,
            "max_steps": max_steps,
            "max_length": max_length,
            "learning_rate": learning_rate,
            "seed": seed,
            "train_pair_count": len(train_pairs),
            "eval_pair_count": len(eval_pairs or []),
            "metrics": metrics,
        },
    )
    digest = atomic_publish_adapter(staging, output_dir)
    return {"method": "dpo", "artifact_path": str(output_dir), "adapter_hash": digest, "metrics": metrics}
