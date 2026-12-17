"""Deterministic, seeded 3-axis CNC milling simulator with separate motion and fault models."""

from __future__ import annotations

import math
import random
from typing import Any

from ...core.schemas import ChannelSample, Episode, PrivateLabel, Snapshot, stable_hash

GENERATOR_VERSION = "cnc-sim-1.0.0"

SCENARIO_CLASSES = (
    "stable",
    "progressive_load",
    "oscillatory",
    "sensor_dropout",
    "insufficient_evidence",
)


def _window_stats(values: list[float | None]) -> tuple[float | None, float | None, float | None, float]:
    n = len(values)
    if n == 0:
        return None, None, None, 1.0
    valid = [(i, v) for i, v in enumerate(values) if v is not None]
    missing_frac = round(1.0 - (len(valid) / n), 4)
    if not valid:
        return None, None, None, 1.0
    ys = [v for _, v in valid]
    mean_v = round(sum(ys) / len(ys), 3)
    peak_v = round(max(ys), 3)
    if len(valid) >= 2:
        x_mean = sum(i for i, _ in valid) / len(valid)
        y_mean = sum(ys) / len(valid)
        denom = sum((i - x_mean) ** 2 for i, _ in valid)
        slope = sum((i - x_mean) * (y - y_mean) for (i, y) in valid) / denom if denom > 1e-9 else 0.0
        slope_v = round(slope, 4)
    else:
        slope_v = 0.0
    return mean_v, peak_v, slope_v, missing_frac


def simulate_cnc_episode(
    *,
    seed: int,
    scenario_class: str,
    split: str = "train",
    family: str = "family_a",
    duration_s: float = 20.0,
    window_s: float = 5.0,
    hidden_label_override: str | None = None,
) -> tuple[Episode, list[Snapshot], PrivateLabel, dict[str, Any]]:
    """Generate a reproducible CNC milling episode with separate drive motion and fault evolution.

    Changing `hidden_label_override` mutates only `PrivateLabel`, leaving `Episode` telemetry
    and `Snapshot` hashes byte-identical (P03).
    """
    if scenario_class not in SCENARIO_CLASSES:
        raise ValueError(f"Unknown scenario_class '{scenario_class}'")

    rng = random.Random(seed)
    cfg = {
        "scenario_class": scenario_class,
        "family": family,
        "duration_s": duration_s,
        "window_s": window_s,
        "spindle_rpm": rng.choice([6000, 8000, 10000]) if family == "family_a" else rng.choice([7500, 9500, 11500]),
        "feed_mm_min": round(rng.uniform(400.0, 900.0), 1),
        "initial_load_pct": round(rng.uniform(22.0, 35.0), 1),
        "onset_s": round(rng.uniform(6.0, 11.0), 1),
        "slope": round(rng.uniform(1.8, 3.6), 2),
        "noise_scale": round(rng.uniform(0.15, 0.45), 2),
    }
    cfg_hash = stable_hash({"generator_version": GENERATOR_VERSION, "seed": seed, "cfg": cfg})

    # Sample at 10 Hz summary grid (200 steps for 20s) for deterministic fast generation
    dt = 0.1
    steps = int(duration_s / dt)
    times = [round(i * dt, 2) for i in range(steps)]

    # Drive trajectories (X, Y, Z motion) kept strictly separate from fault evolution
    x_pos = [round(100.0 * math.sin(0.4 * t), 2) for t in times]
    y_pos = [round(80.0 * math.cos(0.4 * t), 2) for t in times]
    z_pos = [round(-12.0 + 0.5 * math.sin(0.2 * t), 2) for t in times]

    spindle_temp: list[float | None] = []
    vibration_rms: list[float | None] = []
    spindle_load: list[float | None] = []
    coolant_flow: list[float | None] = []

    for t in times:
        n1 = rng.gauss(0.0, cfg["noise_scale"])
        n2 = rng.gauss(0.0, cfg["noise_scale"] * 0.3)
        n3 = rng.gauss(0.0, cfg["noise_scale"] * 1.5)
        n4 = rng.gauss(0.0, 0.25)

        temp = 38.0 + 0.15 * t + n1
        vib = 1.1 + n2
        load = cfg["initial_load_pct"] + n3
        flow = 14.5 + n4

        active = t >= cfg["onset_s"]
        elapsed = max(0.0, t - cfg["onset_s"])

        if scenario_class == "progressive_load" and active:
            load += cfg["slope"] * 2.2 * elapsed
            temp += cfg["slope"] * 0.65 * elapsed
            vib += 0.12 * elapsed
        elif scenario_class == "oscillatory" and active:
            osc = math.sin(2.0 * math.pi * 1.5 * elapsed)
            vib += 1.6 + 0.9 * abs(osc)
            load += 4.0 * osc
        elif scenario_class == "sensor_dropout" and active:
            if t < cfg["onset_s"] + 6.0:
                spindle_temp.append(None)
                vibration_rms.append(round(max(0.1, vib), 3))
                spindle_load.append(round(max(5.0, load), 2))
                coolant_flow.append(None)
                continue
        elif scenario_class == "insufficient_evidence" and abs(t - cfg["onset_s"]) <= 0.2:
            # Single brief 0.4s transient spike without sustained thermal/load progression
            vib += 2.1

        spindle_temp.append(round(temp, 3))
        vibration_rms.append(round(max(0.1, vib), 3))
        spindle_load.append(round(max(5.0, load), 2))
        coolant_flow.append(round(max(0.0, flow), 3))

    telemetry_payload = {
        "times": times,
        "x_mm": x_pos,
        "y_mm": y_pos,
        "z_mm": z_pos,
        "spindle_temp_c": spindle_temp,
        "vibration_rms_mm_s": vibration_rms,
        "spindle_load_pct": spindle_load,
        "coolant_flow_l_min": coolant_flow,
    }
    data_hash = stable_hash(telemetry_payload)

    episode = Episode(
        domain="cnc",
        source_kind="synthetic",
        group_id=f"grp_{family}_{scenario_class}_{seed}",
        split=split,  # type: ignore[arg-type]
        scenario_config_hash=cfg_hash,
        generator_version=GENERATOR_VERSION,
        seed=seed,
        data_hash=data_hash,
    )

    # Build windowed snapshots (visible evidence only)
    snapshots: list[Snapshot] = []
    win_steps = int(window_s / dt)
    for start_idx in range(0, steps, win_steps):
        end_idx = min(steps, start_idx + win_steps)
        t_start = times[start_idx]
        t_end = times[end_idx - 1]
        channels = []
        for ch_name, unit, series in (
            ("spindle_temp", "C", spindle_temp[start_idx:end_idx]),
            ("vibration_rms", "mm/s", vibration_rms[start_idx:end_idx]),
            ("spindle_load", "%", spindle_load[start_idx:end_idx]),
            ("coolant_flow", "L/min", coolant_flow[start_idx:end_idx]),
        ):
            mean_v, peak_v, slope_v, miss_f = _window_stats(series)
            channels.append(
                ChannelSample(
                    channel=ch_name,
                    unit=unit,
                    mean=mean_v,
                    peak=peak_v,
                    slope=slope_v,
                    missing_fraction=miss_f,
                )
            )
        snap = Snapshot(
            episode_id=episode.id,
            domain="cnc",
            t_start=t_start,
            t_end=t_end,
            sample_rate_hz=10.0,
            channels=channels,
        )
        snap.visible_evidence_hash = snap.compute_hash()
        snapshots.append(snap)

    outcome = hidden_label_override or scenario_class
    observable_map = {
        "stable": "nominal_operation",
        "progressive_load": "progressive_load_and_thermal_rise",
        "oscillatory": "sustained_oscillatory_vibration",
        "sensor_dropout": "sensor_dropout_missing_channels",
        "insufficient_evidence": "ambiguous_transient_insufficient_evidence",
    }
    label = PrivateLabel(
        episode_id=episode.id,
        outcome=outcome,
        observable_state=observable_map.get(outcome, outcome),
        eligible_for_eval=(scenario_class != "insufficient_evidence"),
        uncertainty_reason=(
            "Single brief transient spike without corroborating sustained trend"
            if scenario_class == "insufficient_evidence"
            else None
        ),
    )
    return episode, snapshots, label, {"config": cfg, "telemetry": telemetry_payload}


def generate_pilot_corpus(base_seed: int = 1000) -> list[tuple[Episode, list[Snapshot], PrivateLabel, dict[str, Any]]]:
    """Generate 60 independent simulated episodes (12 per class) with grouped 60/20/20 splits."""
    episodes = []
    # 12 episodes per class -> 7 train, 2 val, 3 test (approx 60/20/20 = 35 train, 10 val, 15 test)
    split_schedule = ["train"] * 7 + ["validation"] * 2 + ["test"] * 3
    idx = 0
    for cls_name in SCENARIO_CLASSES:
        for i, split in enumerate(split_schedule):
            family = "family_b" if (split == "test" and i == 11) else "family_a"
            ep = simulate_cnc_episode(
                seed=base_seed + idx,
                scenario_class=cls_name,
                split=split,
                family=family,
            )
            episodes.append(ep)
            idx += 1
    return episodes
