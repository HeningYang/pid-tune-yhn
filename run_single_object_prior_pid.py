from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from demo_build.frequency_candidates import generate_frequency_candidates, identify_frequency_response
from demo_build.identification import RelayIdentificationConfig, rollout_with_relay_identification
from demo_build.rollout import rollout_with_pid
from demo_build.scenario import Scenario, build_plant_config_from_scenario, build_setpoint_schedule_from_scenario
from srail_env.pid import PIDConfig


@dataclass
class SingleObjectConfig:
    dt: float = 0.1
    numerator: float = 0.3
    a2: float = 25.0
    a1: float = 10.0
    a0: float = 1.0
    delay_seconds: float = 3.0
    setpoint: float = 7.5
    disturbance_std: float = 0.0
    seed: int = 0

    identification_steps: int = 2000
    identification_max_steps: int = 4000
    evaluation_steps: int = 1200

    kp_range: tuple[float, float] = (0.0, 15.0)
    ki_range: tuple[float, float] = (0.0, 15.0)
    kd_range: tuple[float, float] = (0.0, 10.0)
    u_min: float | None = -50.0
    u_max: float | None = 50.0
    i_min: float | None = None
    i_max: float | None = None

    baseline_gains: tuple[float, float, float] = (4.0, 0.8, 1.2)
    style_label: str = "balanced"

    relay_amplitude: float = 6.0
    relay_hysteresis: float = 0.2
    relay_integrator_gain: float = 0.25
    relay_gain_margin: float = 1.2
    identification_search_gain_margins: tuple[float, ...] = (1.2, 1.8, 2.5)
    identification_search_hysteresis: tuple[float, ...] = (0.05, 0.1, 0.2)
    identification_search_integrator_gains: tuple[float, ...] = (0.25, 0.5, 1.0)

    frf_nperseg: int = 128
    coherence_threshold: float = 0.3
    frf_w_min: float = 1.5
    frf_w_max: float = 12.0
    frequency_point_multipliers: tuple[float, ...] = (0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.2, 4.0, 5.0, 6.5, 8.0)
    pid_filter_n: float = 20.0
    use_margin_constraints: bool = False
    phase_margin_deg: float | None = None
    gain_margin: float | None = None
    margin_weight: float = 2.0
    margin_wg_quantile: float | None = None
    margin_wp_quantile: float | None = None
    margin_wg: float | None = None
    margin_wp: float | None = None
    kd_target: float | None = None
    kd_weight: float = 0.0
    ki_kp_ratio_target: float | None = None
    ki_kp_ratio_weight: float = 0.0
    su_templates: tuple[tuple[str, float, float], ...] = (
        ("conservative", 0.18, 15.00),
        ("conservative", 0.18, 10.00),
        ("conservative", 0.20, 10.00),
        ("conservative", 0.20, 7.00),
        ("conservative", 0.22, 12.00),
        ("conservative", 0.22, 10.00),
        ("conservative", 0.22, 8.00),
        ("balanced", 0.22, 15.00),
        ("balanced", 0.22, 10.00),
        ("balanced", 0.25, 8.00),
        ("balanced", 0.28, 6.00),
        ("aggressive", 0.25, 6.00),
        ("aggressive", 0.28, 8.00),
        ("aggressive", 0.28, 10.00),
        ("aggressive", 0.28, 15.00),
    )

    out_dir: str = "artifacts/single_object_prior_pid"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and validate an interpretable prior PID for one fixed second-order-delay object."
    )
    parser.add_argument("--style", type=str, default="balanced", choices=("conservative", "balanced", "aggressive"))
    parser.add_argument("--numerator", type=float, default=0.3)
    parser.add_argument("--a2", type=float, default=25.0)
    parser.add_argument("--a1", type=float, default=10.0)
    parser.add_argument("--a0", type=float, default=1.0)
    parser.add_argument("--delay-seconds", type=float, default=3.0)
    parser.add_argument("--setpoint", type=float, default=7.5)
    parser.add_argument("--disturbance-std", type=float, default=0.0)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--identification-steps", type=int, default=2000)
    parser.add_argument("--identification-max-steps", type=int, default=4000)
    parser.add_argument("--evaluation-steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="artifacts/single_object_prior_pid")
    parser.add_argument("--use-margin-constraints", action="store_true")
    parser.add_argument("--phase-margin-deg", type=float, default=None)
    parser.add_argument("--gain-margin", type=float, default=None)
    parser.add_argument("--margin-weight", type=float, default=2.0)
    parser.add_argument("--margin-wg-quantile", type=float, default=None)
    parser.add_argument("--margin-wp-quantile", type=float, default=None)
    parser.add_argument("--margin-wg", type=float, default=None)
    parser.add_argument("--margin-wp", type=float, default=None)
    parser.add_argument("--kd-target", type=float, default=None)
    parser.add_argument("--kd-weight", type=float, default=0.0)
    parser.add_argument("--ki-kp-ratio-target", type=float, default=None)
    parser.add_argument("--ki-kp-ratio-weight", type=float, default=0.0)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> SingleObjectConfig:
    return SingleObjectConfig(
        dt=float(args.dt),
        numerator=float(args.numerator),
        a2=float(args.a2),
        a1=float(args.a1),
        a0=float(args.a0),
        delay_seconds=float(args.delay_seconds),
        setpoint=float(args.setpoint),
        disturbance_std=float(args.disturbance_std),
        identification_steps=int(args.identification_steps),
        identification_max_steps=int(args.identification_max_steps),
        evaluation_steps=int(args.evaluation_steps),
        seed=int(args.seed),
        style_label=str(args.style),
        use_margin_constraints=bool(args.use_margin_constraints),
        phase_margin_deg=None if args.phase_margin_deg is None else float(args.phase_margin_deg),
        gain_margin=None if args.gain_margin is None else float(args.gain_margin),
        margin_weight=float(args.margin_weight),
        margin_wg_quantile=None if args.margin_wg_quantile is None else float(args.margin_wg_quantile),
        margin_wp_quantile=None if args.margin_wp_quantile is None else float(args.margin_wp_quantile),
        margin_wg=None if args.margin_wg is None else float(args.margin_wg),
        margin_wp=None if args.margin_wp is None else float(args.margin_wp),
        kd_target=None if args.kd_target is None else float(args.kd_target),
        kd_weight=float(args.kd_weight),
        ki_kp_ratio_target=None if args.ki_kp_ratio_target is None else float(args.ki_kp_ratio_target),
        ki_kp_ratio_weight=float(args.ki_kp_ratio_weight),
        out_dir=str(args.out_dir),
    )


def build_margin_design(config: SingleObjectConfig) -> dict | None:
    if not bool(config.use_margin_constraints):
        return None
    design = {
        "enabled": True,
        "margin_weight": float(config.margin_weight),
    }
    if config.phase_margin_deg is not None:
        design["phase_margin_deg"] = float(config.phase_margin_deg)
    if config.gain_margin is not None:
        design["gain_margin"] = float(config.gain_margin)
    if config.margin_wg_quantile is not None:
        design["wg_quantile"] = float(config.margin_wg_quantile)
    if config.margin_wp_quantile is not None:
        design["wp_quantile"] = float(config.margin_wp_quantile)
    if config.margin_wg is not None:
        design["wg"] = float(config.margin_wg)
    if config.margin_wp is not None:
        design["wp"] = float(config.margin_wp)
    if config.kd_target is not None and config.kd_weight > 0.0:
        design["kd_target"] = float(config.kd_target)
        design["kd_weight"] = float(config.kd_weight)
    if config.ki_kp_ratio_target is not None and config.ki_kp_ratio_weight > 0.0:
        design["ki_kp_ratio_target"] = float(config.ki_kp_ratio_target)
        design["ki_kp_ratio_weight"] = float(config.ki_kp_ratio_weight)
    return design


def build_fixed_scenario(config: SingleObjectConfig) -> Scenario:
    setpoint_level = "low" if config.setpoint <= 4.0 else ("high" if config.setpoint >= 10.0 else "mid")
    delay_level = "short" if config.delay_seconds < 9.0 else ("long" if config.delay_seconds > 11.0 else "mid")
    disturbance_level = "clean" if config.disturbance_std <= 0.0 else ("strong" if config.disturbance_std >= 0.03 else "mild")
    return Scenario(
        numerator=float(config.numerator),
        a2=float(config.a2),
        a1=float(config.a1),
        a0=float(config.a0),
        delay_seconds=float(config.delay_seconds),
        setpoint=float(config.setpoint),
        disturbance_std=float(config.disturbance_std),
        seed=int(config.seed),
        operating_point_id=0,
        setpoint_level=setpoint_level,
        delay_level=delay_level,
        disturbance_level=disturbance_level,
        setpoint_profile=f"constant_{setpoint_level}",
        scenario_bucket="fixed_single_object",
        setpoint_values=(float(config.setpoint),),
        switch_fractions=(),
    )


def run_identification_attempt(
    *,
    scenario: Scenario,
    config: SingleObjectConfig,
    gain_margin: float,
    hysteresis: float,
    integrator_gain: float,
) -> dict:
    plant_config = build_plant_config_from_scenario(scenario, dt=config.dt)
    dc_gain = float(plant_config.numerator / max(plant_config.a0, 1e-6))
    relay_target_amplitude = float(gain_margin * abs(scenario.setpoint) / max(dc_gain, 1e-6))
    ident_config = RelayIdentificationConfig(
        dt=config.dt,
        relay_amplitude=max(float(config.relay_amplitude), relay_target_amplitude),
        hysteresis=float(hysteresis),
        integrator_gain=float(integrator_gain),
        integral_limit=None if config.u_max is None else 0.8 * abs(float(config.u_max)) / max(float(integrator_gain), 1e-6),
        u_min=config.u_min,
        u_max=config.u_max,
    )

    total_steps = int(config.identification_steps)
    rollout = rollout_with_relay_identification(
        plant_config=plant_config,
        ident_config=ident_config,
        setpoint=float(scenario.setpoint),
        n_steps=total_steps,
        disturbance_std=float(scenario.disturbance_std),
        y0=0.0,
        ydot0=0.0,
        u0=0.0,
        seed=int(scenario.seed),
    )
    while total_steps < int(config.identification_max_steps):
        crossings = count_error_sign_changes(rollout["e"])
        if crossings >= 3:
            break
        extra_steps = min(int(config.identification_steps), int(config.identification_max_steps) - total_steps)
        extra_rollout = rollout_with_relay_identification(
            plant_config=plant_config,
            ident_config=ident_config,
            setpoint=float(scenario.setpoint),
            n_steps=extra_steps,
            disturbance_std=float(scenario.disturbance_std),
            y0=float(rollout["final_y"]),
            ydot0=float(rollout["final_ydot"]),
            u0=float(rollout["final_u"]),
            seed=int(scenario.seed) + total_steps,
        )
        rollout = concat_rollouts(rollout, extra_rollout)
        total_steps += extra_steps

    rollout["ident_config"] = asdict(ident_config)
    return rollout


def run_best_identification_attempt(*, scenario: Scenario, config: SingleObjectConfig) -> tuple[dict, dict]:
    best_rollout = None
    best_result = None
    best_score = -np.inf

    for gain_margin, hysteresis, integrator_gain in product(
        config.identification_search_gain_margins,
        config.identification_search_hysteresis,
        config.identification_search_integrator_gains,
    ):
        rollout = run_identification_attempt(
            scenario=scenario,
            config=config,
            gain_margin=float(gain_margin),
            hysteresis=float(hysteresis),
            integrator_gain=float(integrator_gain),
        )
        result = identify_frequency_response(
            identification_rollout=rollout,
            dt=config.dt,
            nperseg=config.frf_nperseg,
            coherence_threshold=config.coherence_threshold,
            w_min=config.frf_w_min,
            w_max=config.frf_w_max,
            frequency_multipliers=config.frequency_point_multipliers,
        )
        score = identification_score(result=result, oscillation=result.get("oscillation", {}))
        if score > best_score:
            best_score = score
            best_rollout = rollout
            best_result = result
        if result.get("ok", False):
            break

    if best_rollout is None or best_result is None:
        raise RuntimeError("Identification failed before producing any result.")
    return best_rollout, best_result


def count_error_sign_changes(error_signal: np.ndarray) -> int:
    e = np.asarray(error_signal, dtype=float)
    if len(e) < 2:
        return 0
    sign = np.sign(e)
    sign[sign == 0.0] = 1.0
    return int(np.sum(sign[:-1] * sign[1:] < 0.0))


def concat_rollouts(first: dict, second: dict) -> dict:
    combined = {}
    metric_keys = {
        "mse",
        "ise",
        "iae",
        "overshoot",
        "terminal_error",
        "final_y",
        "final_ydot",
        "final_u",
        "max_abs_u",
        "max_abs_y",
    }
    for key, value in first.items():
        if key in metric_keys:
            continue
        if key == "t":
            dt = float(second["t"][1] - second["t"][0]) if len(second["t"]) >= 2 else 0.0
            offset = float(first["t"][-1]) + dt if len(first["t"]) else 0.0
            combined["t"] = np.concatenate([np.asarray(first["t"]), np.asarray(second["t"]) + offset]).astype(np.float32)
        elif isinstance(value, np.ndarray):
            combined[key] = np.concatenate([np.asarray(first[key]), np.asarray(second[key])])
        else:
            combined[key] = value

    e = np.asarray(combined["e"], dtype=np.float32)
    y = np.asarray(combined["y"], dtype=np.float32)
    r = np.asarray(combined["r"], dtype=np.float32)
    u = np.asarray(combined["u"], dtype=np.float32)
    dt = float(combined["t"][1] - combined["t"][0]) if len(combined["t"]) >= 2 else 0.0
    combined["mse"] = float(np.mean(e**2))
    combined["ise"] = float(np.sum(e**2) * dt)
    combined["iae"] = float(np.sum(np.abs(e)) * dt)
    combined["overshoot"] = float(np.max(np.maximum(y - r, 0.0))) if len(y) else 0.0
    combined["terminal_error"] = float(e[-1])
    combined["final_y"] = float(y[-1])
    combined["final_ydot"] = float(second["final_ydot"])
    combined["final_u"] = float(u[-1])
    combined["max_abs_u"] = float(np.max(np.abs(u)))
    combined["max_abs_y"] = float(np.max(np.abs(y)))
    return combined


def identification_score(*, result: dict, oscillation: dict) -> float:
    if result.get("ok", False):
        return 100.0 + float(result.get("coherence") or 0.0)
    stable = bool(oscillation.get("stable", False))
    num_cycles = float(oscillation.get("num_cycles", 0))
    stability_score = float(oscillation.get("stability_score", 0.0))
    usable_points = float(result.get("usable_points", 0))
    return (20.0 if stable else 0.0) + 2.0 * num_cycles + 10.0 * stability_score + usable_points


def choose_prior_candidate(candidates: list[dict], style_label: str) -> dict:
    style_candidates = [c for c in candidates if str(c.get("style_label")) == str(style_label)]
    if not style_candidates:
        raise RuntimeError(f"No candidate generated for style '{style_label}'.")

    def sort_key(item: dict) -> tuple[float, float]:
        residual = item.get("fit_residual")
        score = item.get("score")
        residual_key = float("inf") if residual is None else float(residual)
        score_key = float("inf") if score is None else float(score)
        return score_key, residual_key

    style_candidates.sort(key=sort_key)
    return style_candidates[0]


def evaluate_all_candidates(*, scenario: Scenario, config: SingleObjectConfig, candidates: list[dict]) -> list[dict]:
    evaluations: list[dict] = []
    for idx, candidate in enumerate(candidates):
        gains = np.asarray(candidate["gains"], dtype=np.float32)
        rollout = evaluate_prior_candidate(
            scenario=scenario,
            config=config,
            gains=gains,
        )
        evaluation = dict(candidate)
        evaluation["candidate_id"] = idx
        evaluation["gains"] = gains
        evaluation["rollout"] = rollout
        evaluation["metrics"] = rollout_metrics_summary(rollout)
        evaluations.append(evaluation)
    return evaluations


def evaluate_prior_candidate(*, scenario: Scenario, config: SingleObjectConfig, gains: np.ndarray) -> dict:
    plant_config = build_plant_config_from_scenario(scenario, dt=config.dt)
    pid_config = PIDConfig(
        dt=config.dt,
        u_min=config.u_min,
        u_max=config.u_max,
        i_min=config.i_min,
        i_max=config.i_max,
        derivative_on_measurement=True,
    )
    schedule = build_setpoint_schedule_from_scenario(scenario, int(config.evaluation_steps))
    return rollout_with_pid(
        plant_config=plant_config,
        pid_config=pid_config,
        gains=np.asarray(gains, dtype=np.float32),
        setpoint=float(scenario.setpoint),
        n_steps=int(config.evaluation_steps),
        disturbance_std=float(scenario.disturbance_std),
        setpoint_schedule=schedule,
        y0=0.0,
        ydot0=0.0,
        u0=0.0,
        seed=int(scenario.seed) + 999,
    )


def save_candidate_csv(candidates: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "candidate_id",
        "style_label",
        "source",
        "kp",
        "ki",
        "kd",
        "fit_residual",
        "score",
        "coherence",
        "beta",
        "tau_cl",
        "margin_enabled",
        "phase_margin_deg",
        "gain_margin",
        "wg",
        "wp",
        "margin_residual",
        "total_fit_residual",
        "achieved_phase_margin_deg",
        "achieved_gain_margin",
        "kd_target",
        "kd_weight",
        "ki_kp_ratio_target",
        "ki_kp_ratio_weight",
        "achieved_ki_kp_ratio",
        "mse",
        "ise",
        "iae",
        "overshoot",
        "terminal_error",
        "max_abs_u",
        "max_abs_y",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in candidates:
            gains = np.asarray(item["gains"], dtype=float).reshape(3)
            metrics = item.get("metrics", {})
            writer.writerow(
                {
                    "candidate_id": item.get("candidate_id"),
                    "style_label": item.get("style_label"),
                    "source": item.get("source"),
                    "kp": float(gains[0]),
                    "ki": float(gains[1]),
                    "kd": float(gains[2]),
                    "fit_residual": item.get("fit_residual"),
                    "score": item.get("score"),
                    "coherence": item.get("coherence"),
                    "beta": item.get("beta"),
                    "tau_cl": item.get("tau_cl"),
                    "margin_enabled": item.get("margin_enabled"),
                    "phase_margin_deg": item.get("phase_margin_deg"),
                    "gain_margin": item.get("gain_margin"),
                    "wg": item.get("wg"),
                    "wp": item.get("wp"),
                    "margin_residual": item.get("margin_residual"),
                    "total_fit_residual": item.get("total_fit_residual"),
                    "achieved_phase_margin_deg": item.get("achieved_phase_margin_deg"),
                    "achieved_gain_margin": item.get("achieved_gain_margin"),
                    "kd_target": item.get("kd_target"),
                    "kd_weight": item.get("kd_weight"),
                    "ki_kp_ratio_target": item.get("ki_kp_ratio_target"),
                    "ki_kp_ratio_weight": item.get("ki_kp_ratio_weight"),
                    "achieved_ki_kp_ratio": item.get("achieved_ki_kp_ratio"),
                    "mse": metrics.get("mse"),
                    "ise": metrics.get("ise"),
                    "iae": metrics.get("iae"),
                    "overshoot": metrics.get("overshoot"),
                    "terminal_error": metrics.get("terminal_error"),
                    "max_abs_u": metrics.get("max_abs_u"),
                    "max_abs_y": metrics.get("max_abs_y"),
                }
            )


def plot_identification_and_evaluation(*, identification_rollout: dict, evaluation_rollout: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))

    axes[0, 0].plot(identification_rollout["t"], identification_rollout["r"], "k--", linewidth=1.5, label="setpoint")
    axes[0, 0].plot(identification_rollout["t"], identification_rollout["y"], linewidth=1.5, label="y")
    axes[0, 0].set_title("Identification Output")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    axes[1, 0].plot(identification_rollout["t"], identification_rollout["u_probe"], linewidth=1.5, label="u_probe")
    axes[1, 0].plot(identification_rollout["t"], identification_rollout["u_plant"], linewidth=1.2, label="u_plant")
    axes[1, 0].set_title("Identification Input")
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    axes[2, 0].plot(identification_rollout["t"], identification_rollout["e"], linewidth=1.5, label="e")
    axes[2, 0].set_title("Identification Error")
    axes[2, 0].set_xlabel("Time [s]")
    axes[2, 0].grid(True)
    axes[2, 0].legend()

    axes[0, 1].plot(evaluation_rollout["t"], evaluation_rollout["r"], "k--", linewidth=1.5, label="setpoint")
    axes[0, 1].plot(evaluation_rollout["t"], evaluation_rollout["y"], linewidth=1.5, label="y")
    axes[0, 1].set_title("Prior-PID Closed-Loop Output")
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    axes[1, 1].plot(evaluation_rollout["t"], evaluation_rollout["u"], linewidth=1.5, label="u")
    axes[1, 1].set_title("Prior-PID Control")
    axes[1, 1].grid(True)
    axes[1, 1].legend()

    axes[2, 1].plot(evaluation_rollout["t"], evaluation_rollout["e"], linewidth=1.5, label="e")
    axes[2, 1].set_title("Prior-PID Error")
    axes[2, 1].set_xlabel("Time [s]")
    axes[2, 1].grid(True)
    axes[2, 1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_candidate_comparison(*, identification_rollout: dict, evaluations: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    axes[0, 0].plot(identification_rollout["t"], identification_rollout["y"], color="black", linewidth=1.6, label="ident y")
    axes[0, 0].plot(identification_rollout["t"], identification_rollout["r"], "k--", linewidth=1.2, label="setpoint")
    axes[0, 0].set_title("Identification Rollout")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    style_colors = {
        "conservative": "#1f77b4",
        "balanced": "#2ca02c",
        "aggressive": "#d62728",
    }

    for item in evaluations:
        rollout = item["rollout"]
        style = str(item.get("style_label"))
        cid = int(item.get("candidate_id", -1))
        label = f"C{cid}-{style[0].upper()} b={item.get('beta')}, t={item.get('tau_cl')}"
        color = style_colors.get(style, None)
        axes[0, 1].plot(rollout["t"], rollout["y"], linewidth=1.3, color=color, alpha=0.9, label=label)
        axes[1, 0].plot(rollout["t"], rollout["u"], linewidth=1.1, color=color, alpha=0.9)

    if evaluations:
        axes[0, 1].plot(evaluations[0]["rollout"]["t"], evaluations[0]["rollout"]["r"], "k--", linewidth=1.1, label="setpoint")
    axes[0, 1].set_title("All Prior-PID Outputs")
    axes[0, 1].grid(True)
    axes[0, 1].legend(fontsize=8, ncol=2)

    axes[1, 0].set_title("All Prior-PID Controls")
    axes[1, 0].grid(True)
    axes[1, 0].set_xlabel("Time [s]")

    labels = [f"C{int(item['candidate_id'])}" for item in evaluations]
    mse_values = [float(item["metrics"]["mse"]) for item in evaluations]
    overshoot_values = [float(item["metrics"]["overshoot"]) for item in evaluations]
    x = np.arange(len(evaluations))
    width = 0.4
    axes[1, 1].bar(x - width / 2, mse_values, width=width, label="MSE")
    axes[1, 1].bar(x + width / 2, overshoot_values, width=width, label="Overshoot")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(labels, rotation=45, ha="right")
    axes[1, 1].set_title("Candidate Metrics")
    axes[1, 1].grid(True, axis="y")
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_baseline_selected_best_comparison(
    *,
    baseline_rollout: dict,
    selected_candidate: dict,
    best_candidate: dict,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    series = [
        {
            "label": "Baseline PID",
            "rollout": baseline_rollout,
            "color": "#555555",
            "linestyle": "-",
            "metrics": rollout_metrics_summary(baseline_rollout),
        },
        {
            "label": f"Selected {selected_candidate.get('style_label')} prior",
            "rollout": selected_candidate["rollout"],
            "color": "#2ca02c",
            "linestyle": "-",
            "metrics": selected_candidate["metrics"],
        },
        {
            "label": f"Best {best_candidate.get('style_label')} prior",
            "rollout": best_candidate["rollout"],
            "color": "#1f77b4",
            "linestyle": "-",
            "metrics": best_candidate["metrics"],
        },
    ]
    # Avoid drawing the same rollout twice if the selected prior is also the best one.
    if selected_candidate.get("candidate_id") == best_candidate.get("candidate_id"):
        series = series[:2]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    reference = series[0]["rollout"]
    axes[0, 0].plot(reference["t"], reference["r"], "k--", linewidth=1.4, label="setpoint")
    for item in series:
        rollout = item["rollout"]
        axes[0, 0].plot(
            rollout["t"],
            rollout["y"],
            linewidth=1.7,
            color=item["color"],
            linestyle=item["linestyle"],
            label=item["label"],
        )
    axes[0, 0].set_title("Closed-Loop Output")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    for item in series:
        rollout = item["rollout"]
        axes[0, 1].plot(rollout["t"], rollout["e"], linewidth=1.5, color=item["color"], label=item["label"])
    axes[0, 1].set_title("Tracking Error")
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    for item in series:
        rollout = item["rollout"]
        axes[1, 0].plot(rollout["t"], rollout["u"], linewidth=1.3, color=item["color"], label=item["label"])
    axes[1, 0].set_title("Control Input")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].grid(True)

    labels = [item["label"] for item in series]
    mse_values = [float(item["metrics"]["mse"]) for item in series]
    overshoot_values = [float(item["metrics"]["overshoot"]) for item in series]
    terminal_values = [abs(float(item["metrics"]["terminal_error"])) for item in series]
    x = np.arange(len(series))
    width = 0.25
    axes[1, 1].bar(x - width, mse_values, width=width, label="MSE")
    axes[1, 1].bar(x, overshoot_values, width=width, label="Overshoot")
    axes[1, 1].bar(x + width, terminal_values, width=width, label="|Terminal error|")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1, 1].set_title("Metrics")
    axes[1, 1].grid(True, axis="y")
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def rollout_metrics_summary(rollout: dict) -> dict:
    return {
        "mse": float(rollout["mse"]),
        "ise": float(rollout["ise"]),
        "iae": float(rollout["iae"]),
        "overshoot": float(rollout["overshoot"]),
        "terminal_error": float(rollout["terminal_error"]),
        "max_abs_u": float(rollout["max_abs_u"]),
        "max_abs_y": float(rollout["max_abs_y"]),
    }


def main() -> None:
    args = parse_args()
    config = build_config(args)
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenario = build_fixed_scenario(config)
    identification_rollout, identification_result = run_best_identification_attempt(scenario=scenario, config=config)
    margin_design = build_margin_design(config)

    candidates = generate_frequency_candidates(
        identification_result=identification_result,
        baseline_gains=config.baseline_gains,
        rng=np.random.default_rng(config.seed),
        candidates_per_style=max(1, sum(1 for style, _, _ in config.su_templates if style == config.style_label)),
        kp_range=config.kp_range,
        ki_range=config.ki_range,
        kd_range=config.kd_range,
        pid_filter_n=config.pid_filter_n,
        margin_design=margin_design,
        su_templates=config.su_templates,
    )
    evaluated_candidates = evaluate_all_candidates(scenario=scenario, config=config, candidates=candidates)
    prior_candidate = choose_prior_candidate(evaluated_candidates, style_label=config.style_label)
    prior_gains = np.asarray(prior_candidate["gains"], dtype=np.float32)
    evaluation_rollout = prior_candidate["rollout"]
    baseline_rollout = evaluate_prior_candidate(
        scenario=scenario,
        config=config,
        gains=np.asarray(config.baseline_gains, dtype=np.float32),
    )
    best_candidate = min(evaluated_candidates, key=lambda item: float(item["metrics"]["mse"]))

    save_candidate_csv(evaluated_candidates, out_dir / "prior_candidates.csv")
    plot_identification_and_evaluation(
        identification_rollout=identification_rollout,
        evaluation_rollout=evaluation_rollout,
        out_path=out_dir / "single_object_prior_pid.png",
    )
    plot_candidate_comparison(
        identification_rollout=identification_rollout,
        evaluations=evaluated_candidates,
        out_path=out_dir / "candidate_comparison.png",
    )
    plot_baseline_selected_best_comparison(
        baseline_rollout=baseline_rollout,
        selected_candidate=prior_candidate,
        best_candidate=best_candidate,
        out_path=out_dir / "baseline_selected_best_comparison.png",
    )

    summary = {
        "config": asdict(config),
        "scenario": asdict(scenario),
        "identification_ok": bool(identification_result.get("ok", False)),
        "identification_reason": identification_result.get("reason"),
        "identification_coherence": identification_result.get("coherence"),
        "identification_usable_points": identification_result.get("usable_points"),
        "identification_high_coherence_points": identification_result.get("high_coherence_points"),
        "identification_nperseg_used": identification_result.get("nperseg_used"),
        "identification_frequencies_rad_s": identification_result.get("w", np.array([])).tolist(),
        "selected_style": config.style_label,
        "selected_prior_gains": {
            "kp": float(prior_gains[0]),
            "ki": float(prior_gains[1]),
            "kd": float(prior_gains[2]),
        },
        "selected_candidate": {
            "source": prior_candidate.get("source"),
            "fit_residual": prior_candidate.get("fit_residual"),
            "total_fit_residual": prior_candidate.get("total_fit_residual"),
            "coherence": prior_candidate.get("coherence"),
            "beta": prior_candidate.get("beta"),
            "tau_cl": prior_candidate.get("tau_cl"),
            "margin_enabled": prior_candidate.get("margin_enabled"),
            "phase_margin_deg": prior_candidate.get("phase_margin_deg"),
            "gain_margin": prior_candidate.get("gain_margin"),
            "wg": prior_candidate.get("wg"),
            "wp": prior_candidate.get("wp"),
            "margin_residual": prior_candidate.get("margin_residual"),
            "achieved_phase_margin_deg": prior_candidate.get("achieved_phase_margin_deg"),
            "achieved_gain_margin": prior_candidate.get("achieved_gain_margin"),
            "kd_target": prior_candidate.get("kd_target"),
            "kd_weight": prior_candidate.get("kd_weight"),
            "ki_kp_ratio_target": prior_candidate.get("ki_kp_ratio_target"),
            "ki_kp_ratio_weight": prior_candidate.get("ki_kp_ratio_weight"),
            "achieved_ki_kp_ratio": prior_candidate.get("achieved_ki_kp_ratio"),
        },
        "evaluation_metrics": rollout_metrics_summary(evaluation_rollout),
        "baseline_gains": {
            "kp": float(config.baseline_gains[0]),
            "ki": float(config.baseline_gains[1]),
            "kd": float(config.baseline_gains[2]),
        },
        "baseline_metrics": rollout_metrics_summary(baseline_rollout),
        "best_candidate_by_mse": {
            "candidate_id": int(best_candidate["candidate_id"]),
            "style_label": best_candidate.get("style_label"),
            "source": best_candidate.get("source"),
            "kp": float(np.asarray(best_candidate["gains"], dtype=float)[0]),
            "ki": float(np.asarray(best_candidate["gains"], dtype=float)[1]),
            "kd": float(np.asarray(best_candidate["gains"], dtype=float)[2]),
            "fit_residual": best_candidate.get("fit_residual"),
            "total_fit_residual": best_candidate.get("total_fit_residual"),
            "coherence": best_candidate.get("coherence"),
            "beta": best_candidate.get("beta"),
            "tau_cl": best_candidate.get("tau_cl"),
            "margin_enabled": best_candidate.get("margin_enabled"),
            "phase_margin_deg": best_candidate.get("phase_margin_deg"),
            "gain_margin": best_candidate.get("gain_margin"),
            "wg": best_candidate.get("wg"),
            "wp": best_candidate.get("wp"),
            "margin_residual": best_candidate.get("margin_residual"),
            "achieved_phase_margin_deg": best_candidate.get("achieved_phase_margin_deg"),
            "achieved_gain_margin": best_candidate.get("achieved_gain_margin"),
            "kd_target": best_candidate.get("kd_target"),
            "kd_weight": best_candidate.get("kd_weight"),
            "ki_kp_ratio_target": best_candidate.get("ki_kp_ratio_target"),
            "ki_kp_ratio_weight": best_candidate.get("ki_kp_ratio_weight"),
            "achieved_ki_kp_ratio": best_candidate.get("achieved_ki_kp_ratio"),
            "metrics": best_candidate.get("metrics"),
        },
        "all_candidates": [
            {
                "candidate_id": int(item["candidate_id"]),
                "style_label": item.get("style_label"),
                "kp": float(np.asarray(item["gains"], dtype=float)[0]),
                "ki": float(np.asarray(item["gains"], dtype=float)[1]),
                "kd": float(np.asarray(item["gains"], dtype=float)[2]),
                "fit_residual": item.get("fit_residual"),
                "total_fit_residual": item.get("total_fit_residual"),
                "coherence": item.get("coherence"),
                "beta": item.get("beta"),
                "tau_cl": item.get("tau_cl"),
                "margin_enabled": item.get("margin_enabled"),
                "phase_margin_deg": item.get("phase_margin_deg"),
                "gain_margin": item.get("gain_margin"),
                "wg": item.get("wg"),
                "wp": item.get("wp"),
                "margin_residual": item.get("margin_residual"),
                "achieved_phase_margin_deg": item.get("achieved_phase_margin_deg"),
                "achieved_gain_margin": item.get("achieved_gain_margin"),
                "kd_target": item.get("kd_target"),
                "kd_weight": item.get("kd_weight"),
                "ki_kp_ratio_target": item.get("ki_kp_ratio_target"),
                "ki_kp_ratio_weight": item.get("ki_kp_ratio_weight"),
                "achieved_ki_kp_ratio": item.get("achieved_ki_kp_ratio"),
                "metrics": item.get("metrics"),
            }
            for item in evaluated_candidates
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nSingle-object prior PID generation complete.")
    print(f"Output directory: {out_dir}")
    print(f"Identification ok: {summary['identification_ok']}")
    print(f"Identification coherence: {summary['identification_coherence']}")
    print(f"Usable frequency points: {summary['identification_usable_points']}")
    print(f"High-coherence points: {summary['identification_high_coherence_points']}")
    print(f"FRF nperseg used: {summary['identification_nperseg_used']}")
    print(
        "Selected prior gains: "
        f"Kp={summary['selected_prior_gains']['kp']:.4f}, "
        f"Ki={summary['selected_prior_gains']['ki']:.4f}, "
        f"Kd={summary['selected_prior_gains']['kd']:.4f}"
    )
    print("Evaluation metrics:")
    for key, value in summary["evaluation_metrics"].items():
        print(f"  {key}: {value:.6f}")
    print(f"Saved figure: {out_dir / 'single_object_prior_pid.png'}")
    print(f"Saved comparison figure: {out_dir / 'candidate_comparison.png'}")
    print(f"Saved baseline/prior figure: {out_dir / 'baseline_selected_best_comparison.png'}")
    print(f"Saved summary: {out_dir / 'summary.json'}")
    print(f"Saved candidates: {out_dir / 'prior_candidates.csv'}")


if __name__ == "__main__":
    main()
