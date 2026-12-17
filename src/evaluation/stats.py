"""Paired evaluation statistics: McNemar exact test, Wilson CI, group bootstrap, and denominators."""

from __future__ import annotations

import math
import random
from typing import Any


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p_hat = successes / total
    denom = 1.0 + (z**2) / total
    center = p_hat + (z**2) / (2.0 * total)
    spread = z * math.sqrt((p_hat * (1.0 - p_hat) + (z**2) / (4.0 * total)) / total)
    return round(max(0.0, (center - spread) / denom) * 100.0, 1), round(
        min(1.0, (center + spread) / denom) * 100.0, 1
    )


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test for discordant pairs (b=base-only, c=candidate-only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) * (0.5**n) for i in range(k + 1))
    return round(min(1.0, 2.0 * p), 6)


def paired_comparison_summary(
    cases: list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute matched paired accuracy, discordant counts, McNemar p, missingness, and ties.

    Each item in `cases` has:
      group_id, base_correct (bool|None), cand_correct (bool|None),
      base_malformed (bool), cand_malformed (bool),
      human_choice ('A'|'B'|'tie'|'both_wrong'|'uncertain'|None).
    Malformed/missing predictions are counted as failures in denominator `total`.
    """
    total = len(cases)
    base_missing = sum(1 for c in cases if c.get("base_correct") is None or c.get("base_malformed"))
    cand_missing = sum(1 for c in cases if c.get("cand_correct") is None or c.get("cand_malformed"))

    base_ok_list = [bool(c.get("base_correct")) and not bool(c.get("base_malformed")) for c in cases]
    cand_ok_list = [bool(c.get("cand_correct")) and not bool(c.get("cand_malformed")) for c in cases]

    base_ok = sum(base_ok_list)
    cand_ok = sum(cand_ok_list)

    b_base_only = sum(1 for bo, co in zip(base_ok_list, cand_ok_list, strict=True) if bo and not co)
    c_cand_only = sum(1 for bo, co in zip(base_ok_list, cand_ok_list, strict=True) if not bo and co)
    both_ok = sum(1 for bo, co in zip(base_ok_list, cand_ok_list, strict=True) if bo and co)
    both_fail = sum(1 for bo, co in zip(base_ok_list, cand_ok_list, strict=True) if not bo and not co)

    # Group-level paired difference bootstrap
    groups: dict[str, list[float]] = {}
    for c, bo, co in zip(cases, base_ok_list, cand_ok_list, strict=True):
        gid = str(c.get("group_id", c.get("id", "g")))
        groups.setdefault(gid, []).append((1.0 if co else 0.0) - (1.0 if bo else 0.0))
    group_means = [sum(v) / len(v) for v in groups.values()]
    rng = random.Random(seed)
    boot_diffs: list[float] = []
    if group_means:
        for _ in range(n_boot):
            sample = [rng.choice(group_means) for _ in range(len(group_means))]
            boot_diffs.append(sum(sample) / len(sample))
        boot_diffs.sort()
        ci_low = round(boot_diffs[int(0.025 * len(boot_diffs))] * 100.0, 2)
        ci_high = round(boot_diffs[int(0.975 * len(boot_diffs))] * 100.0, 2)
    else:
        ci_low, ci_high = 0.0, 0.0

    # Blinded human votes summary
    votes = [c.get("human_choice") for c in cases if c.get("human_choice") is not None]
    vote_counts = {
        "A": sum(1 for v in votes if v == "A"),
        "B": sum(1 for v in votes if v == "B"),
        "tie": sum(1 for v in votes if v == "tie"),
        "both_wrong": sum(1 for v in votes if v == "both_wrong"),
        "uncertain": sum(1 for v in votes if v == "uncertain"),
        "total_votes": len(votes),
    }

    return {
        "total_cases": total,
        "group_count": len(groups),
        "base_correct": base_ok,
        "base_accuracy_pct": round(100.0 * base_ok / max(1, total), 1),
        "base_wilson_95_ci": wilson_ci(base_ok, total),
        "cand_correct": cand_ok,
        "cand_accuracy_pct": round(100.0 * cand_ok / max(1, total), 1),
        "cand_wilson_95_ci": wilson_ci(cand_ok, total),
        "base_missing_or_malformed": base_missing,
        "cand_missing_or_malformed": cand_missing,
        "discordant_b_base_only": b_base_only,
        "discordant_c_cand_only": c_cand_only,
        "concordant_both_pass": both_ok,
        "concordant_both_fail": both_fail,
        "mcnemar_exact_p": mcnemar_exact(b_base_only, c_cand_only),
        "paired_diff_pp": round(100.0 * (cand_ok - base_ok) / max(1, total), 2),
        "paired_diff_group_bootstrap_95_ci_pp": [ci_low, ci_high],
        "human_votes": vote_counts,
    }
