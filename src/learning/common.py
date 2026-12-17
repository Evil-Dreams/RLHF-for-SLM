"""Shared QLoRA/LoRA setup, manifest writing, and atomic adapter publishing."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def sha256_dir(directory: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(directory)).encode("utf-8"))
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
    return h.hexdigest()


def atomic_publish_adapter(staging_dir: Path, final_dir: Path) -> str:
    """Checksum staged adapter and atomically move to final_dir."""
    digest = sha256_dir(staging_dir)
    if final_dir.exists():
        shutil.rmtree(final_dir)
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(staging_dir), str(final_dir))
    return digest


def load_trainable_qlora(
    *,
    model_path: str,
    load_in_4bit: bool = True,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    trust_remote_code: bool = False,
) -> tuple[Any, Any, list[str]]:
    """Load base model (frozen) and attach a fresh trainable LoRA adapter."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from ..runtime.local_runtime import enumerate_linear_modules

    local_only = Path(model_path).exists()
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=local_only, trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    kwargs: dict[str, Any] = {
        "local_files_only": local_only,
        "trust_remote_code": trust_remote_code,
    }
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        kwargs["device_map"] = "auto"
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["torch_dtype"] = torch.bfloat16
    else:
        kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    if use_cuda and load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    targets = enumerate_linear_modules(model)
    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    peft_model = get_peft_model(model, lora_cfg)
    for p in peft_model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    return peft_model, tokenizer, targets


def write_manifest(out_dir: Path, payload: dict[str, Any]) -> Path:
    path = out_dir / "training_manifest.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
