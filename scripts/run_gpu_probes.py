"""Real 4-bit GPU inference probe + tiny 2-step DPO fixture probe (T06 / P08)."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch

from src.domains.cnc.adapter import CNCDomainAdapter
from src.domains.cnc.simulator import simulate_cnc_episode
from src.learning.dpo import run_dpo
from src.runtime.local_runtime import LocalModelRuntime

LEGACY_PHI3 = r"P:\Final Year Project\Existing\RLHF for SLM\models\Phi-3-mini-4k-instruct"


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "runs" / "gpu_probe_20261217"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Real 4-bit inference probe
    rt = LocalModelRuntime(offline=True)
    load_info = rt.load(model_path=LEGACY_PHI3, load_in_4bit=True)
    _, snaps, _, _ = simulate_cnc_episode(seed=42, scenario_class="progressive_load")
    prompt = CNCDomainAdapter().render_prompt(snaps[-1])
    gen = rt.generate(prompt=prompt, max_new_tokens=96, temperature=0.1, seed=42)
    rt.unload()

    # 2. Tiny 2-step DPO fixture probe (segregated fixture, NOT research data)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    adapter_dir = out_dir / "fixture_dpo_adapter"
    train_pairs = [
        {
            "prompt": prompt,
            "chosen": "Observable condition: progressive load and spindle temperature rise in 15.0-19.9s. Inspect tooling and lubrication.",
            "rejected": "Everything is normal. Continue cutting at full speed.",
        },
        {
            "prompt": "Simulated CNC window: vibration_rms=2.8 mm/s, spindle_temp=41.2 C. Summarize.",
            "chosen": "Observable condition: elevated oscillatory vibration (2.8 mm/s) with nominal temperature (41.2 C). Inspect spindle balance.",
            "rejected": "Severe thermal runaway detected.",
        },
    ]
    dpo_res = run_dpo(
        model_path=LEGACY_PHI3,
        train_pairs=train_pairs,
        output_dir=adapter_dir,
        load_in_4bit=True,
        lora_rank=8,
        lora_alpha=16,
        max_steps=2,
        gradient_accumulation_steps=1,
        max_length=384,
        seed=42,
    )
    dpo_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0

    # 3. Cold reload verification (T06)
    rt2 = LocalModelRuntime(offline=True)
    reload_info = rt2.load(model_path=LEGACY_PHI3, adapter_path=adapter_dir, load_in_4bit=True)
    gen_after = rt2.generate(prompt=prompt, max_new_tokens=96, temperature=0.1, seed=42)
    rt2.unload()

    summary = {
        "inference_probe": {
            "load": load_info,
            "latency_ms": gen.latency_ms,
            "input_tokens": gen.input_tokens,
            "output_tokens": gen.output_tokens,
            "text_preview": gen.text[:240],
        },
        "dpo_fixture_probe": {
            "adapter_hash": dpo_res["adapter_hash"],
            "metrics": dpo_res["metrics"],
            "peak_gpu_allocated_mb": dpo_peak_mb,
        },
        "cold_reload_probe": {
            "load": reload_info,
            "latency_ms": gen_after.latency_ms,
            "output_tokens": gen_after.output_tokens,
            "text_preview": gen_after.text[:240],
        },
    }
    (out_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
