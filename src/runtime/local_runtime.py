"""Typed local model runtime supporting 4-bit NF4 base weights, PEFT adapters, and offline mode."""

from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class GenerationOutput:
    text: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    model_id: str
    adapter_path: str | None


class LocalModelRuntime:
    """Manages loading/unloading a single local SLM (optionally with a PEFT adapter)."""

    def __init__(self, *, offline: bool = True):
        self.offline = offline
        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded_key: tuple[str, str | None, bool] | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    @property
    def loaded_key(self) -> tuple[str, str | None, bool] | None:
        return self._loaded_key

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._loaded_key = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def load(
        self,
        *,
        model_path: str | Path,
        adapter_path: str | Path | None = None,
        load_in_4bit: bool = True,
        trust_remote_code: bool = False,
    ) -> dict[str, Any]:
        if self.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        model_str = str(model_path)
        adapter_str = str(adapter_path) if adapter_path else None
        key = (model_str, adapter_str, load_in_4bit)
        if self._loaded_key == key and self.is_loaded:
            return {"status": "already_loaded", "model_path": model_str, "adapter_path": adapter_str}

        self.unload()

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        local_only = Path(model_str).exists() or self.offline
        tok_src = adapter_str if (adapter_str and (Path(adapter_str) / "tokenizer_config.json").is_file()) else model_str
        tokenizer = AutoTokenizer.from_pretrained(
            tok_src,
            local_files_only=local_only,
            trust_remote_code=trust_remote_code,
        )
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        kwargs: dict[str, Any] = {
            "local_files_only": local_only,
            "trust_remote_code": trust_remote_code,
        }
        if torch.cuda.is_available():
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

        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(model_str, **kwargs)
        if adapter_str:
            model = PeftModel.from_pretrained(model, adapter_str, is_trainable=False)
        model.eval()
        load_s = round(time.perf_counter() - t0, 3)

        self._model = model
        self._tokenizer = tokenizer
        self._loaded_key = key

        peak_mb = 0.0
        if torch.cuda.is_available():
            peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

        return {
            "status": "loaded",
            "model_path": model_str,
            "adapter_path": adapter_str,
            "load_in_4bit": load_in_4bit,
            "load_seconds": load_s,
            "peak_gpu_allocated_mb": peak_mb,
        }

    def generate(
        self,
        *,
        prompt: str,
        system_prompt: str | None = None,
        max_new_tokens: int = 220,
        temperature: float = 0.1,
        seed: int = 42,
    ) -> GenerationOutput:
        if not self.is_loaded:
            raise RuntimeError("No model is currently loaded in LocalModelRuntime")

        import torch

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if hasattr(self._tokenizer, "apply_chat_template") and self._tokenizer.chat_template:
            rendered = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            rendered = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"

        inputs = self._tokenizer(rendered, return_tensors="pt", truncation=True, max_length=4096)
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[-1])

        torch.manual_seed(seed)
        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature

        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = self._model.generate(**inputs, **gen_kwargs)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        gen_only = out_ids[0][input_len:]
        text = self._tokenizer.decode(gen_only, skip_special_tokens=True).strip()
        return GenerationOutput(
            text=text,
            latency_ms=latency_ms,
            input_tokens=input_len,
            output_tokens=int(gen_only.shape[-1]),
            model_id=self._loaded_key[0] if self._loaded_key else "",
            adapter_path=self._loaded_key[1] if self._loaded_key else None,
        )


def enumerate_linear_modules(model: Any) -> list[str]:
    """Enumerate actual linear/quantized projection module suffixes on a loaded model."""
    names: set[str] = set()
    for name, mod in model.named_modules():
        cls_name = type(mod).__name__.lower()
        if "linear" in cls_name and not name.endswith("lm_head"):
            names.add(name.split(".")[-1])
    return sorted(names)


def parse_diagnosis_json(raw_text: str) -> dict[str, Any] | None:
    """Attempt to extract structured JSON diagnosis if present."""
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(raw_text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None
