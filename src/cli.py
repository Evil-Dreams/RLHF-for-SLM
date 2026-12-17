"""Command-line interface for RLHF-SLM-Research."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core.db import Database
from .core.service import CoreService
from .domains.cnc.simulator import generate_pilot_corpus, simulate_cnc_episode
from .legacy.preservation import DEFAULT_LEGACY_ROOT, run_m1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rlhf-slm", description="RLHF for Small Language Models CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check Python, CUDA, GPU, and local model readiness")

    inv = sub.add_parser("inventory-legacy", help="M1: Snapshot legacy DB and run A0-A1")
    inv.add_argument("--legacy-root", type=Path, default=DEFAULT_LEGACY_ROOT)

    sim = sub.add_parser("simulate", help="Run deterministic CNC simulation replay")
    sim.add_argument("--seed", type=int, default=42)
    sim.add_argument("--scenario-class", default="stable")
    sim.add_argument("--output", type=Path, default=None)

    prep = sub.add_parser("prepare-data", help="Generate 60-episode CNC simulation pilot corpus")
    prep.add_argument("--seed", type=int, default=1000)
    prep.add_argument("--db", type=Path, default=Path("local/rlhf_slm.db"))

    srv = sub.add_parser("serve", help="Start local FastAPI + UI server")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)

    act = sub.add_parser("activate", help="Activate a validated candidate model")
    act.add_argument("model_id")
    act.add_argument("--actor", default="local-researcher")
    act.add_argument("--reason", required=True)
    act.add_argument("--db", type=Path, default=Path("local/rlhf_slm.db"))

    rb = sub.add_parser("rollback", help="Rollback to previous verified model")
    rb.add_argument("--actor", default="local-researcher")
    rb.add_argument("--reason", required=True)
    rb.add_argument("--db", type=Path, default=Path("local/rlhf_slm.db"))

    sub.add_parser("offline-check", help="Verify offline environment flags and local paths")

    args = parser.parse_args(argv)

    if args.command == "doctor":
        import torch

        info = {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "legacy_phi3_exists": (DEFAULT_LEGACY_ROOT / "models" / "Phi-3-mini-4k-instruct").is_dir(),
        }
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "inventory-legacy":
        res = run_m1(legacy_root=args.legacy_root)
        print(json.dumps({"integrity": res["manifest"]["sqlite_snapshot"]["integrity_check"], "a0": res["a0"], "a1_diag_base": res["a1"]["baseline_recomputed"]["diagnostic_correct"], "a1_diag_adap": res["a1"]["adapted_recomputed"]["diagnostic_correct"]}, indent=2))
        return 0

    if args.command == "simulate":
        ep, snaps, lbl, sim_data = simulate_cnc_episode(seed=args.seed, scenario_class=args.scenario_class)
        out = {"episode": ep.model_dump(), "snapshot_hashes": [s.visible_evidence_hash for s in snaps], "data_hash": ep.data_hash}
        if args.output:
            args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "prepare-data":
        corpus = generate_pilot_corpus(base_seed=args.seed)
        print(json.dumps({"episodes": len(corpus), "first_hash": corpus[0][0].data_hash}, indent=2))
        return 0

    if args.command == "serve":
        import uvicorn

        uvicorn.run("src.api.app:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.command == "activate":
        svc = CoreService(Database(args.db))
        print(json.dumps(svc.activate_model(candidate_id=args.model_id, actor=args.actor, reason=args.reason).model_dump(), indent=2))
        return 0

    if args.command == "rollback":
        svc = CoreService(Database(args.db))
        print(json.dumps(svc.rollback_model(actor=args.actor, reason=args.reason).model_dump(), indent=2))
        return 0

    if args.command == "offline-check":
        import os

        print(json.dumps({"HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"), "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE")}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
