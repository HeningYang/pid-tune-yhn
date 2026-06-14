from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from demo_build.frequency_candidates import generate_frequency_candidates, identify_frequency_response
from demo_build.identification import RelayIdentificationConfig
from demo_build.multiobjective_frequency_prior import (
    MultiObjectivePIDPriorConfig,
    optimize_multiobjective_pid_prior,
)
from srail_env.fourth_order_plant import FourthOrderFlexibleDelayPlant, FourthOrderFlexibleDelayPlantConfig
from srail_env.pid import PIDConfig, PIDController
from run_window_pid_tuner import (
    PROBLEM_TO_CODE,
    WindowPIDTunerConfig,
    close_previous_history_event,
    compute_window_metrics,
    gain_bounds,
    select_window_update,
    startup_guard_release_ready,
    write_event_csv,
)


@dataclass
class FourthOrderPriorWindowConfig:
    dt: float = 0.1
    n_steps: int = 1200
    seed: int = 0
    setpoint: float = 7.5

    numerator: float = 0.3
    a2: float = 25.0
    a1: float = 10.0
    a0: float = 1.0
    flex_omega: float = 1.4
    flex_zeta: float = 0.12
    delay_seconds: float = 1.0

    plant_gain_scale: float = 1.0
    plant_gain_scale_after: float | None = 0.75
    flex_omega_after: float | None = None
    flex_zeta_after: float | None = 0.08
    plant_change_fraction: float = 0.5

    load_disturbance: float = -4.0
    load_disturbance_fraction: float = 0.55
    measurement_noise_std: float = 0.0
    measurement_noise_std_after: float | None = 0.04
    measurement_noise_change_fraction: float = 0.5

    u_min: float = -50.0
    u_max: float = 50.0
    i_min: float = -80.0
    i_max: float = 80.0

    relay_amplitude: float = 5.0
    relay_hysteresis: float = 0.18
    relay_integrator_gain: float = 0.20
    identification_steps: int = 1600
    identification_max_steps: int = 3200
    identification_search_gain_margins: tuple[float, ...] = (0.8, 1.1, 1.5)
    identification_search_hysteresis: tuple[float, ...] = (0.08, 0.14, 0.20)
    identification_search_integrator_gains: tuple[float, ...] = (0.15, 0.25, 0.40)

    frf_nperseg: int = 256
    coherence_threshold: float = 0.25
    frf_w_min: float = 0.20
    frf_w_max: float = 4.0
    pid_filter_n: float = 20.0
    candidates_per_style: int = 2
    kp_max: float = 80.0
    ki_max: float = 40.0
    kd_max: float = 20.0
    prior_method: str = "multi_objective"
    phase_margin_deg: float = 75.0
    gain_margin: float = 3.0
    margin_weight: float = 2.0
    kd_target: float = 0.12
    kd_weight: float = 40.0
    prior_kd_floor: float = 0.0
    ki_kp_ratio_target: float = 0.10
    ki_kp_ratio_weight: float = 80.0
    template_profile: str = "current"
    multiobjective_samples: int = 8000
    multiobjective_elite: int = 12
    multiobjective_refine_rounds: int = 8
    multiobjective_target_crossover: float | None = None
    multiobjective_ms_max: float = 1.80
    multiobjective_mt_max: float = 1.45
    multiobjective_flexible_band_min: float | None = None
    multiobjective_kd_floor: float = 5.0
    multiobjective_ki_kp_ratio_weight: float = 600.0
    multiobjective_step_fraction: float = 0.65

    baseline_kp: float = 4.0
    baseline_ki: float = 0.8
    baseline_kd: float = 1.2
    run_baseline: bool = False
    run_plain_window: bool = False
    run_frequency_constrained_window: bool = True

    window_seconds: float = 10.0
    update_seconds: float = 5.0
    min_window_seconds: float = 10.0
    online_kp_max: float = 15.0
    online_ki_max: float = 5.0
    online_kd_max: float = 5.0
    use_startup_guard: bool = True
    startup_guard_max_seconds: float = 45.0
    kp_trust_max_scale: float = 1.35
    ki_kp_ratio_max_scale: float = 1.70
    kd_kp_ratio_max_scale: float = 2.20

    out_dir: str = "artifacts/fourth_order_prior_window_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fourth-order flexible-mode bridge experiment: frequency prior PID + window-level tuning."
    )
    parser.add_argument("--out-dir", type=str, default=FourthOrderPriorWindowConfig.out_dir)
    parser.add_argument("--seed", type=int, default=FourthOrderPriorWindowConfig.seed)
    parser.add_argument("--n-steps", type=int, default=FourthOrderPriorWindowConfig.n_steps)
    parser.add_argument("--dt", type=float, default=FourthOrderPriorWindowConfig.dt)
    parser.add_argument("--setpoint", type=float, default=FourthOrderPriorWindowConfig.setpoint)
    parser.add_argument("--delay-seconds", type=float, default=FourthOrderPriorWindowConfig.delay_seconds)
    parser.add_argument("--flex-omega", type=float, default=FourthOrderPriorWindowConfig.flex_omega)
    parser.add_argument("--flex-zeta", type=float, default=FourthOrderPriorWindowConfig.flex_zeta)
    parser.add_argument("--plant-gain-scale-after", type=float, default=FourthOrderPriorWindowConfig.plant_gain_scale_after)
    parser.add_argument("--flex-zeta-after", type=float, default=FourthOrderPriorWindowConfig.flex_zeta_after)
    parser.add_argument("--plant-change-fraction", type=float, default=FourthOrderPriorWindowConfig.plant_change_fraction)
    parser.add_argument("--load-disturbance", type=float, default=FourthOrderPriorWindowConfig.load_disturbance)
    parser.add_argument("--load-disturbance-fraction", type=float, default=FourthOrderPriorWindowConfig.load_disturbance_fraction)
    parser.add_argument("--measurement-noise-std-after", type=float, default=FourthOrderPriorWindowConfig.measurement_noise_std_after)
    parser.add_argument(
        "--measurement-noise-change-fraction",
        type=float,
        default=FourthOrderPriorWindowConfig.measurement_noise_change_fraction,
    )
    parser.add_argument("--window-seconds", type=float, default=FourthOrderPriorWindowConfig.window_seconds)
    parser.add_argument("--update-seconds", type=float, default=FourthOrderPriorWindowConfig.update_seconds)
    parser.add_argument(
        "--prior-method",
        choices=("template", "multi_objective"),
        default=FourthOrderPriorWindowConfig.prior_method,
    )
    parser.add_argument(
        "--template-profile",
        choices=("current", "conservative", "very_conservative"),
        default=FourthOrderPriorWindowConfig.template_profile,
    )
    parser.add_argument("--phase-margin-deg", type=float, default=FourthOrderPriorWindowConfig.phase_margin_deg)
    parser.add_argument("--gain-margin", type=float, default=FourthOrderPriorWindowConfig.gain_margin)
    parser.add_argument("--kd-target", type=float, default=FourthOrderPriorWindowConfig.kd_target)
    parser.add_argument("--kd-weight", type=float, default=FourthOrderPriorWindowConfig.kd_weight)
    parser.add_argument("--prior-kd-floor", type=float, default=FourthOrderPriorWindowConfig.prior_kd_floor)
    parser.add_argument("--multiobjective-samples", type=int, default=FourthOrderPriorWindowConfig.multiobjective_samples)
    parser.add_argument("--multiobjective-target-crossover", type=float, default=None)
    parser.add_argument("--multiobjective-ms-max", type=float, default=FourthOrderPriorWindowConfig.multiobjective_ms_max)
    parser.add_argument("--multiobjective-mt-max", type=float, default=FourthOrderPriorWindowConfig.multiobjective_mt_max)
    parser.add_argument("--multiobjective-flexible-band-min", type=float, default=None)
    parser.add_argument("--multiobjective-kd-floor", type=float, default=FourthOrderPriorWindowConfig.multiobjective_kd_floor)
    parser.add_argument(
        "--multiobjective-ki-kp-ratio-weight",
        type=float,
        default=FourthOrderPriorWindowConfig.multiobjective_ki_kp_ratio_weight,
    )
    parser.add_argument("--multiobjective-step-fraction", type=float, default=FourthOrderPriorWindowConfig.multiobjective_step_fraction)
    parser.add_argument("--run-baseline", action="store_true")
    parser.add_argument("--run-plain-window", action="store_true")
    parser.add_argument("--skip-frequency-window", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> FourthOrderPriorWindowConfig:
    return FourthOrderPriorWindowConfig(
        dt=float(args.dt),
        n_steps=int(args.n_steps),
        seed=int(args.seed),
        setpoint=float(args.setpoint),
        delay_seconds=float(args.delay_seconds),
        flex_omega=float(args.flex_omega),
        flex_zeta=float(args.flex_zeta),
        plant_gain_scale_after=None if args.plant_gain_scale_after is None else float(args.plant_gain_scale_after),
        flex_zeta_after=None if args.flex_zeta_after is None else float(args.flex_zeta_after),
        plant_change_fraction=float(args.plant_change_fraction),
        load_disturbance=float(args.load_disturbance),
        load_disturbance_fraction=float(args.load_disturbance_fraction),
        measurement_noise_std_after=None
        if args.measurement_noise_std_after is None
        else float(args.measurement_noise_std_after),
        measurement_noise_change_fraction=float(args.measurement_noise_change_fraction),
        window_seconds=float(args.window_seconds),
        update_seconds=float(args.update_seconds),
        prior_method=str(args.prior_method),
        template_profile=str(args.template_profile),
        phase_margin_deg=float(args.phase_margin_deg),
        gain_margin=float(args.gain_margin),
        kd_target=float(args.kd_target),
        kd_weight=float(args.kd_weight),
        prior_kd_floor=float(args.prior_kd_floor),
        multiobjective_samples=int(args.multiobjective_samples),
        multiobjective_target_crossover=None
        if args.multiobjective_target_crossover is None
        else float(args.multiobjective_target_crossover),
        multiobjective_ms_max=float(args.multiobjective_ms_max),
        multiobjective_mt_max=float(args.multiobjective_mt_max),
        multiobjective_flexible_band_min=None
        if args.multiobjective_flexible_band_min is None
        else float(args.multiobjective_flexible_band_min),
        multiobjective_kd_floor=float(args.multiobjective_kd_floor),
        multiobjective_ki_kp_ratio_weight=float(args.multiobjective_ki_kp_ratio_weight),
        multiobjective_step_fraction=float(args.multiobjective_step_fraction),
        run_baseline=bool(args.run_baseline),
        run_plain_window=bool(args.run_plain_window),
        run_frequency_constrained_window=not bool(args.skip_frequency_window),
        out_dir=str(args.out_dir),
    )


def build_plant_config(config: FourthOrderPriorWindowConfig) -> FourthOrderFlexibleDelayPlantConfig:
    return FourthOrderFlexibleDelayPlantConfig(
        dt=float(config.dt),
        delay_seconds=float(config.delay_seconds),
        numerator=float(config.numerator) * float(config.plant_gain_scale),
        a2=float(config.a2),
        a1=float(config.a1),
        a0=float(config.a0),
        flex_omega=float(config.flex_omega),
        flex_zeta=float(config.flex_zeta),
    )


def build_pid_config(config: FourthOrderPriorWindowConfig) -> PIDConfig:
    return PIDConfig(
        dt=float(config.dt),
        u_min=float(config.u_min),
        u_max=float(config.u_max),
        i_min=float(config.i_min),
        i_max=float(config.i_max),
        derivative_on_measurement=True,
    )


def build_window_config(
    config: FourthOrderPriorWindowConfig,
    *,
    init_gains: np.ndarray,
    use_frequency_prior_constraints: bool,
) -> WindowPIDTunerConfig:
    return WindowPIDTunerConfig(
        dt=float(config.dt),
        n_steps=int(config.n_steps),
        seed=int(config.seed),
        setpoint=float(config.setpoint),
        init_kp=float(init_gains[0]),
        init_ki=float(init_gains[1]),
        init_kd=float(init_gains[2]),
        baseline_kp=float(config.baseline_kp),
        baseline_ki=float(config.baseline_ki),
        baseline_kd=float(config.baseline_kd),
        kp_max=float(config.online_kp_max),
        ki_max=float(config.online_ki_max),
        kd_max=float(config.online_kd_max),
        u_min=float(config.u_min),
        u_max=float(config.u_max),
        i_min=float(config.i_min),
        i_max=float(config.i_max),
        window_seconds=float(config.window_seconds),
        update_seconds=float(config.update_seconds),
        min_window_seconds=float(config.min_window_seconds),
        use_startup_guard=bool(config.use_startup_guard),
        startup_guard_max_seconds=float(config.startup_guard_max_seconds),
        use_frequency_prior_constraints=bool(use_frequency_prior_constraints),
        kp_trust_max_scale=float(config.kp_trust_max_scale),
        ki_kp_ratio_max_scale=float(config.ki_kp_ratio_max_scale),
        kd_kp_ratio_max_scale=float(config.kd_kp_ratio_max_scale),
    )


def change_step(config: FourthOrderPriorWindowConfig, n_steps: int) -> int | None:
    if config.plant_gain_scale_after is None and config.flex_omega_after is None and config.flex_zeta_after is None:
        return None
    return int(np.clip(round(float(config.plant_change_fraction) * int(n_steps)), 0, int(n_steps)))


def load_disturbance_profile(config: FourthOrderPriorWindowConfig, n_steps: int) -> np.ndarray:
    d = np.zeros(int(n_steps), dtype=np.float32)
    if abs(float(config.load_disturbance)) > 1e-12:
        start = int(np.clip(round(float(config.load_disturbance_fraction) * int(n_steps)), 0, int(n_steps)))
        d[start:] = float(config.load_disturbance)
    return d


def noise_profile(config: FourthOrderPriorWindowConfig, n_steps: int) -> np.ndarray:
    sigma = np.full(int(n_steps), float(config.measurement_noise_std), dtype=np.float32)
    if config.measurement_noise_std_after is not None:
        start = int(np.clip(round(float(config.measurement_noise_change_fraction) * int(n_steps)), 0, int(n_steps)))
        sigma[start:] = float(config.measurement_noise_std_after)
    return sigma


def apply_plant_change(plant: FourthOrderFlexibleDelayPlant, config: FourthOrderPriorWindowConfig) -> None:
    if config.plant_gain_scale_after is not None:
        plant.config.numerator = float(config.numerator) * float(config.plant_gain_scale_after)
    if config.flex_omega_after is not None:
        plant.config.flex_omega = float(config.flex_omega_after)
    if config.flex_zeta_after is not None:
        plant.config.flex_zeta = float(config.flex_zeta_after)
    plant._set_effective_matrices()


def rollout_with_relay_identification_fourth_order(
    config: FourthOrderPriorWindowConfig,
    ident_config: RelayIdentificationConfig,
    *,
    n_steps: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    plant = FourthOrderFlexibleDelayPlant(build_plant_config(config))
    current_y = plant.reset(y0=0.0, ydot0=0.0, u0=0.0)
    relay_state = 1.0
    integral = 0.0
    dt = float(config.dt)
    setpoint = float(config.setpoint)

    t = np.arange(int(n_steps), dtype=np.float32) * dt
    r = np.full(int(n_steps), setpoint, dtype=np.float32)
    y = np.zeros(int(n_steps), dtype=np.float32)
    y_meas = np.zeros(int(n_steps), dtype=np.float32)
    u = np.zeros(int(n_steps), dtype=np.float32)
    u_probe = np.zeros(int(n_steps), dtype=np.float32)
    e = np.zeros(int(n_steps), dtype=np.float32)

    for k in range(int(n_steps)):
        measurement = float(current_y + rng.normal(0.0, float(config.measurement_noise_std)))
        error = setpoint - measurement
        if error > float(ident_config.hysteresis):
            relay_state = 1.0
        elif error < -float(ident_config.hysteresis):
            relay_state = -1.0
        integral += error * dt
        if ident_config.integral_limit is not None:
            integral = float(np.clip(integral, -abs(float(ident_config.integral_limit)), abs(float(ident_config.integral_limit))))
        relay_u = float(ident_config.relay_amplitude) * relay_state
        current_u = relay_u + float(ident_config.integrator_gain) * integral
        current_u = float(np.clip(current_u, float(config.u_min), float(config.u_max)))
        current_y = plant.step(current_u)

        y[k] = float(current_y)
        y_meas[k] = float(measurement)
        u[k] = current_u
        u_probe[k] = relay_u
        e[k] = float(setpoint - current_y)

    return finalize_rollout(
        t=t,
        r=r,
        y=y,
        y_meas=y_meas,
        u=u,
        e=e,
        gains=np.asarray([np.nan, np.nan, np.nan], dtype=np.float32),
        load_disturbance=np.zeros_like(t, dtype=np.float32),
        update_flag=np.zeros_like(t, dtype=np.float32),
        problem_code=np.zeros_like(t, dtype=np.float32),
        extra={"u_probe": u_probe, "u_plant": u.copy(), "u_pid": np.zeros_like(u), "identification_mode": "relay"},
    )


def run_best_identification(config: FourthOrderPriorWindowConfig) -> tuple[dict, dict]:
    best_rollout: dict | None = None
    best_result: dict | None = None
    best_score = -np.inf
    dc_gain = float(config.numerator / max(config.a0, 1e-6))

    for gain_margin, hysteresis, integrator_gain in product(
        config.identification_search_gain_margins,
        config.identification_search_hysteresis,
        config.identification_search_integrator_gains,
    ):
        relay_target = float(gain_margin) * abs(float(config.setpoint)) / max(dc_gain, 1e-6)
        ident_config = RelayIdentificationConfig(
            dt=float(config.dt),
            relay_amplitude=max(float(config.relay_amplitude), relay_target),
            hysteresis=float(hysteresis),
            integrator_gain=float(integrator_gain),
            integral_limit=0.8 * abs(float(config.u_max)) / max(float(integrator_gain), 1e-6),
            u_min=float(config.u_min),
            u_max=float(config.u_max),
        )
        rollout = rollout_with_relay_identification_fourth_order(
            config,
            ident_config,
            n_steps=int(config.identification_steps),
            seed=int(config.seed),
        )
        result = identify_frequency_response(
            identification_rollout=rollout,
            dt=float(config.dt),
            nperseg=int(config.frf_nperseg),
            coherence_threshold=float(config.coherence_threshold),
            w_min=float(config.frf_w_min),
            w_max=float(config.frf_w_max),
            usable_points_min=3,
        )
        score = identification_score(result)
        if score > best_score:
            best_score = score
            best_rollout = rollout
            best_result = result
            best_rollout["ident_config"] = asdict(ident_config)
        if bool(result.get("ok", False)):
            break

    if best_rollout is None or best_result is None:
        raise RuntimeError("Identification did not produce any result.")
    return best_rollout, best_result


def identification_score(result: dict) -> float:
    if result.get("ok", False):
        return 100.0 + float(result.get("coherence") or 0.0)
    osc = result.get("oscillation", {})
    return (
        (20.0 if bool(osc.get("stable", False)) else 0.0)
        + 2.0 * float(osc.get("num_cycles", 0.0))
        + 10.0 * float(osc.get("stability_score", 0.0))
        + float(result.get("usable_points", 0.0))
    )


def margin_design(config: FourthOrderPriorWindowConfig) -> dict:
    return {
        "enabled": True,
        "phase_margin_deg": float(config.phase_margin_deg),
        "gain_margin": float(config.gain_margin),
        "margin_weight": float(config.margin_weight),
        "kd_target": float(config.kd_target),
        "kd_weight": float(config.kd_weight),
        "ki_kp_ratio_target": float(config.ki_kp_ratio_target),
        "ki_kp_ratio_weight": float(config.ki_kp_ratio_weight),
    }


def frequency_templates(config: FourthOrderPriorWindowConfig) -> tuple[tuple[str, float, float], ...]:
    profile = str(config.template_profile)
    if profile == "very_conservative":
        return (
            ("balanced", 6.00, 48.0),
            ("balanced", 8.00, 48.0),
            ("balanced", 8.00, 36.0),
            ("balanced", 10.00, 36.0),
            ("balanced", 6.00, 36.0),
            ("balanced", 8.00, 28.0),
        )
    if profile == "conservative":
        return (
            ("balanced", 3.00, 28.0),
            ("balanced", 3.00, 20.0),
            ("balanced", 4.00, 28.0),
            ("balanced", 5.00, 28.0),
            ("balanced", 3.00, 16.0),
            ("balanced", 4.00, 20.0),
        )
    return (
        ("conservative", 0.18, 12.0),
        ("conservative", 0.20, 10.0),
        ("conservative", 0.22, 8.0),
        ("balanced", 0.22, 8.0),
        ("balanced", 0.25, 6.0),
        ("balanced", 0.28, 5.0),
        ("aggressive", 0.25, 4.0),
        ("aggressive", 0.28, 3.5),
    )


def apply_prior_gain_floors(candidates: list[dict], config: FourthOrderPriorWindowConfig) -> list[dict]:
    kd_floor = max(float(config.prior_kd_floor), 0.0)
    if kd_floor <= 0.0:
        return candidates
    adjusted = []
    for item in candidates:
        copied = dict(item)
        gains = np.asarray(copied.get("gains", np.zeros(3)), dtype=np.float32).copy()
        if float(gains[2]) < kd_floor:
            gains[2] = np.float32(min(kd_floor, float(config.kd_max)))
            copied["gains"] = gains
            copied["kd_floor_applied"] = True
        else:
            copied["kd_floor_applied"] = False
        adjusted.append(copied)
    return adjusted


def generate_template_prior_candidates(identification_result: dict, config: FourthOrderPriorWindowConfig) -> list[dict]:
    candidates = generate_frequency_candidates(
        identification_result,
        baseline_gains=np.asarray([config.baseline_kp, config.baseline_ki, config.baseline_kd], dtype=np.float32),
        rng=np.random.default_rng(int(config.seed)),
        candidates_per_style=int(config.candidates_per_style),
        kp_range=(0.0, float(config.kp_max)),
        ki_range=(0.0, float(config.ki_max)),
        kd_range=(0.0, float(config.kd_max)),
        pid_filter_n=float(config.pid_filter_n),
        margin_design=margin_design(config),
        su_templates=frequency_templates(config),
    )
    candidates = apply_prior_gain_floors(candidates, config)
    return sorted(candidates, key=lambda item: float(item.get("score", item.get("fit_residual", 1e9)) or 1e9))


def build_multiobjective_prior_config(config: FourthOrderPriorWindowConfig) -> MultiObjectivePIDPriorConfig:
    return MultiObjectivePIDPriorConfig(
        kp_range=(0.0, float(config.kp_max)),
        ki_range=(0.0, float(config.ki_max)),
        kd_range=(0.0, float(config.kd_max)),
        pid_filter_n=float(config.pid_filter_n),
        num_global_samples=int(config.multiobjective_samples),
        num_elite=int(config.multiobjective_elite),
        num_refine_rounds=int(config.multiobjective_refine_rounds),
        seed=int(config.seed),
        target_crossover=config.multiobjective_target_crossover,
        phase_margin_min_deg=float(config.phase_margin_deg),
        gain_margin_min=float(config.gain_margin),
        ms_max=float(config.multiobjective_ms_max),
        mt_max=float(config.multiobjective_mt_max),
        flexible_band_min=config.multiobjective_flexible_band_min,
        kd_floor=float(config.multiobjective_kd_floor),
        ki_kp_ratio_target=float(config.ki_kp_ratio_target),
        ki_kp_ratio_weight=float(config.multiobjective_ki_kp_ratio_weight),
        setpoint_for_step_check=float(config.setpoint),
        u_limit_for_step_check=float(config.u_max),
        step_control_fraction=float(config.multiobjective_step_fraction),
    )


def generate_multiobjective_prior_candidate(
    identification_result: dict,
    config: FourthOrderPriorWindowConfig,
    *,
    template_candidates: list[dict],
) -> dict:
    candidate = optimize_multiobjective_pid_prior(
        identification_result,
        config=build_multiobjective_prior_config(config),
        initial_candidates=template_candidates,
    )
    candidate["coherence"] = identification_result.get("coherence")
    candidate["beta"] = None
    candidate["tau_cl"] = None
    candidate["fit_residual"] = candidate.get("objective")
    return candidate


def generate_prior_candidates(identification_result: dict, config: FourthOrderPriorWindowConfig) -> list[dict]:
    template_candidates = generate_template_prior_candidates(identification_result, config)
    if str(config.prior_method) == "template":
        return template_candidates
    multiobjective_candidate = generate_multiobjective_prior_candidate(
        identification_result,
        config,
        template_candidates=template_candidates,
    )
    return [multiobjective_candidate] + template_candidates


def choose_prior(candidates: list[dict]) -> dict:
    if not candidates:
        raise RuntimeError("No PID prior candidate generated.")
    multiobjective = [item for item in candidates if str(item.get("source")) == "multi_objective_frequency"]
    if multiobjective:
        return min(multiobjective, key=lambda item: float(item.get("objective", item.get("score", 1e18))))
    return candidates[0]


def rollout_fixed_pid(config: FourthOrderPriorWindowConfig, gains: np.ndarray, *, seed_offset: int = 2000) -> dict:
    return rollout_fourth_order_pid(
        config=config,
        gains0=np.asarray(gains, dtype=np.float32),
        window_config=None,
        use_window_tuning=False,
        seed=int(config.seed) + int(seed_offset),
    )[0]


def rollout_window_pid(
    config: FourthOrderPriorWindowConfig,
    gains0: np.ndarray,
    *,
    use_frequency_prior_constraints: bool,
    seed_offset: int,
) -> tuple[dict, list[dict]]:
    window_config = build_window_config(
        config,
        init_gains=np.asarray(gains0, dtype=np.float32),
        use_frequency_prior_constraints=use_frequency_prior_constraints,
    )
    return rollout_fourth_order_pid(
        config=config,
        gains0=np.asarray(gains0, dtype=np.float32),
        window_config=window_config,
        use_window_tuning=True,
        seed=int(config.seed) + int(seed_offset),
    )


def rollout_fourth_order_pid(
    *,
    config: FourthOrderPriorWindowConfig,
    gains0: np.ndarray,
    window_config: WindowPIDTunerConfig | None,
    use_window_tuning: bool,
    seed: int,
) -> tuple[dict, list[dict]]:
    rng = np.random.default_rng(seed)
    n_steps = int(config.n_steps)
    plant = FourthOrderFlexibleDelayPlant(build_plant_config(config))
    pid = PIDController(build_pid_config(config))
    current_y = plant.reset(y0=0.0, ydot0=0.0, u0=0.0)
    pid.reset()

    t = np.arange(n_steps, dtype=np.float32) * float(config.dt)
    r = np.full(n_steps, float(config.setpoint), dtype=np.float32)
    load_d = load_disturbance_profile(config, n_steps)
    noise = noise_profile(config, n_steps)
    plant_switch = change_step(config, n_steps)
    change_done = False

    y = np.zeros(n_steps, dtype=np.float32)
    y_meas = np.zeros(n_steps, dtype=np.float32)
    u = np.zeros(n_steps, dtype=np.float32)
    e = np.zeros(n_steps, dtype=np.float32)
    kp = np.zeros(n_steps, dtype=np.float32)
    ki = np.zeros(n_steps, dtype=np.float32)
    kd = np.zeros(n_steps, dtype=np.float32)
    update_flag = np.zeros(n_steps, dtype=np.float32)
    problem_code = np.zeros(n_steps, dtype=np.float32)

    gains = np.asarray(gains0, dtype=np.float32).copy()
    history: list[dict] = []
    best_score = float("inf")
    best_gains = gains.copy()
    startup_released = not (window_config and window_config.use_startup_guard)
    if window_config is not None:
        window_steps = max(1, int(round(float(window_config.window_seconds) / float(config.dt))))
        min_window_steps = max(1, int(round(float(window_config.min_window_seconds) / float(config.dt))))
        update_steps = max(1, int(round(float(window_config.update_seconds) / float(config.dt))))
    else:
        window_steps = min_window_steps = update_steps = n_steps + 1
    next_update = min_window_steps

    for k in range(n_steps):
        if plant_switch is not None and (not change_done) and k >= plant_switch:
            apply_plant_change(plant, config)
            if use_window_tuning:
                best_score = float("inf")
                best_gains = gains.copy()
            change_done = True

        measurement = float(current_y + rng.normal(0.0, float(noise[k])))
        error = float(r[k]) - measurement
        current_u = pid.step(error=error, gains=tuple(float(x) for x in gains), output=measurement)
        current_y = plant.step(float(current_u + load_d[k]))

        y[k] = float(current_y)
        y_meas[k] = float(measurement)
        u[k] = float(current_u)
        e[k] = float(r[k] - current_y)

        if use_window_tuning and window_config is not None and k >= next_update and k >= min_window_steps:
            start = max(0, k + 1 - window_steps)
            metrics = compute_window_metrics(
                t=t[start : k + 1],
                r=r[start : k + 1],
                y=y[start : k + 1],
                u=u[start : k + 1],
                e=e[start : k + 1],
                config=window_config,
            )
            operating_active = bool(plant_switch is not None and 0 <= (k - plant_switch) * float(config.dt) <= 20.0)
            metrics["setpoint_transition_active"] = False
            metrics["setpoint_transition_age"] = float("nan")
            metrics["operating_transition_active"] = operating_active
            metrics["operating_transition_age"] = float((k - plant_switch) * float(config.dt)) if operating_active else float("nan")
            release_ready = startup_guard_release_ready(metrics, window_config)
            max_age_reached = bool(float(t[k]) >= float(window_config.startup_guard_max_seconds))
            if (not startup_released) and (release_ready or max_age_reached):
                startup_released = True
            metrics["startup_guard_release_ready"] = bool(release_ready)
            metrics["startup_guard_max_age_reached"] = bool(max_age_reached)
            metrics["startup_guard_active"] = bool(window_config.use_startup_guard and not startup_released)
            metrics["startup_guard_released"] = bool(startup_released)
            close_previous_history_event(history, current_score=float(metrics["score"]), config=window_config)
            eligible_for_best = not metrics["startup_guard_active"] and not metrics["operating_transition_active"]
            metrics["eligible_for_best_score"] = bool(eligible_for_best)
            if eligible_for_best and float(metrics["score"]) < best_score:
                best_score = float(metrics["score"])
                best_gains = gains.copy()

            gains_before = gains.copy()
            gains, info = select_window_update(
                gains=gains,
                metrics=metrics,
                history=history,
                best_score=best_score,
                best_gains=best_gains,
                config=window_config,
            )
            delta_norm = float(np.linalg.norm(gains - gains_before, ord=1))
            update_flag[k] = 1.0 if delta_norm > 1e-9 else 0.0
            problem_code[k] = float(PROBLEM_TO_CODE.get(str(info["problem"]), -1))
            event = {
                "step": int(k),
                "time": float(t[k]),
                "window_start_time": float(t[start]),
                "gains_before": [float(x) for x in gains_before],
                "gains_after": [float(x) for x in gains],
                "score_before": float(metrics["score"]),
                "best_score_before": float(best_score),
                **metrics,
                **info,
            }
            history.append(event)
            next_update = k + update_steps

        kp[k] = float(gains[0])
        ki[k] = float(gains[1])
        kd[k] = float(gains[2])

    if use_window_tuning and window_config is not None:
        close_previous_history_event(history, current_score=float(np.mean(np.abs(e[-window_steps:]))), config=window_config)

    rollout = finalize_rollout(
        t=t,
        r=r,
        y=y,
        y_meas=y_meas,
        u=u,
        e=e,
        gains=gains,
        load_disturbance=load_d,
        update_flag=update_flag,
        problem_code=problem_code,
        kp=kp,
        ki=ki,
        kd=kd,
        extra={"measurement_noise_std": noise, "plant_change_step": plant_switch},
    )
    return rollout, history


def finalize_rollout(
    *,
    t: np.ndarray,
    r: np.ndarray,
    y: np.ndarray,
    y_meas: np.ndarray,
    u: np.ndarray,
    e: np.ndarray,
    gains: np.ndarray,
    load_disturbance: np.ndarray,
    update_flag: np.ndarray,
    problem_code: np.ndarray,
    kp: np.ndarray | None = None,
    ki: np.ndarray | None = None,
    kd: np.ndarray | None = None,
    extra: dict | None = None,
) -> dict:
    dt = float(t[1] - t[0]) if len(t) >= 2 else 0.0
    rollout = {
        "t": t,
        "r": r,
        "y": y,
        "y_meas": y_meas,
        "u": u,
        "u_pid": u.copy(),
        "u_probe": np.zeros_like(u, dtype=np.float32),
        "u_plant": u.copy(),
        "e": e,
        "gains": np.asarray(gains, dtype=np.float32),
        "kp": np.full_like(t, float(gains[0]), dtype=np.float32) if kp is None else kp,
        "ki": np.full_like(t, float(gains[1]), dtype=np.float32) if ki is None else ki,
        "kd": np.full_like(t, float(gains[2]), dtype=np.float32) if kd is None else kd,
        "load_disturbance": load_disturbance,
        "update_flag": update_flag,
        "problem_code": problem_code,
        "mse": float(np.mean(e**2)),
        "ise": float(np.sum(e**2) * dt),
        "iae": float(np.sum(np.abs(e)) * dt),
        "overshoot": float(np.max(np.maximum(y - r, 0.0))) if len(y) else 0.0,
        "terminal_error": float(e[-1]) if len(e) else 0.0,
        "final_y": float(y[-1]) if len(y) else 0.0,
        "final_u": float(u[-1]) if len(u) else 0.0,
        "final_ydot": float((y[-1] - y[-2]) / dt) if len(y) >= 2 and dt > 0.0 else 0.0,
        "max_abs_u": float(np.max(np.abs(u))) if len(u) else 0.0,
        "max_abs_y": float(np.max(np.abs(y))) if len(y) else 0.0,
        "num_gain_updates": int(np.sum(update_flag)),
    }
    if extra:
        rollout.update(extra)
    return rollout


def metric_summary(rollout: dict) -> dict:
    keys = ["mse", "ise", "iae", "overshoot", "terminal_error", "final_y", "final_u", "max_abs_u", "max_abs_y", "num_gain_updates"]
    out = {key: float(rollout[key]) for key in keys if key in rollout}
    out["last20_mean_abs_error"] = float(np.mean(np.abs(np.asarray(rollout["e"])[-200:])))
    out["final_kp"] = float(np.asarray(rollout["kp"])[-1])
    out["final_ki"] = float(np.asarray(rollout["ki"])[-1])
    out["final_kd"] = float(np.asarray(rollout["kd"])[-1])
    return out


def save_candidate_csv(candidates: list[dict], out_path: Path) -> None:
    fieldnames = [
        "candidate_id",
        "source",
        "style_label",
        "kp",
        "ki",
        "kd",
        "score",
        "objective",
        "fit_residual",
        "coherence",
        "beta",
        "tau_cl",
        "phase_margin_deg",
        "gain_margin",
        "ms",
        "mt",
        "wg",
        "target_wc",
        "flexible_excitation",
        "control_penalty",
        "step_control_penalty",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, item in enumerate(candidates):
            gains = np.asarray(item.get("gains", np.zeros(3)), dtype=float)
            writer.writerow(
                {
                    "candidate_id": idx,
                    "source": item.get("source"),
                    "style_label": item.get("style_label"),
                    "kp": float(gains[0]),
                    "ki": float(gains[1]),
                    "kd": float(gains[2]),
                    "score": item.get("score"),
                    "objective": item.get("objective"),
                    "fit_residual": item.get("fit_residual"),
                    "coherence": item.get("coherence"),
                    "beta": item.get("beta"),
                    "tau_cl": item.get("tau_cl"),
                    "phase_margin_deg": item.get("phase_margin_deg"),
                    "gain_margin": item.get("gain_margin"),
                    "ms": item.get("ms"),
                    "mt": item.get("mt"),
                    "wg": item.get("wg"),
                    "target_wc": item.get("target_wc"),
                    "flexible_excitation": item.get("flexible_excitation"),
                    "control_penalty": item.get("control_penalty"),
                    "step_control_penalty": item.get("step_control_penalty"),
                }
            )


def save_plot(
    *,
    identification_rollout: dict,
    rollouts: dict[str, dict],
    histories: dict[str, list[dict]],
    config: FourthOrderPriorWindowConfig,
    out_path: Path,
) -> None:
    colors = {
        "baseline": "#888888",
        "fixed_prior": "#4D4D4D",
        "plain_window": "#E69F00",
        "freq_window": "#0072B2",
    }
    labels = {
        "baseline": "baseline PID",
        "fixed_prior": "fixed frequency-prior PID",
        "plain_window": "window PID tuner",
        "freq_window": "frequency-constrained window PID tuner",
    }
    first = rollouts["fixed_prior"]
    fig, axes = plt.subplots(5, 1, figsize=(14, 15), sharex=False)
    fig.suptitle("Fourth-order flexible-mode plant: frequency prior + window tuning", fontsize=14)

    axes[0].plot(identification_rollout["t"], identification_rollout["r"], "k--", linewidth=1.2, label="setpoint")
    axes[0].plot(identification_rollout["t"], identification_rollout["y"], color="#0072B2", linewidth=1.3, label="relay identification y")
    axes[0].plot(identification_rollout["t"], identification_rollout["u"], color="#E69F00", linewidth=1.0, alpha=0.75, label="relay u")
    axes[0].set_title("Relay identification")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    for key, rollout in rollouts.items():
        axes[1].plot(rollout["t"], rollout["y"], color=colors[key], linewidth=1.4, label=labels[key])
    axes[1].plot(first["t"], first["r"], "k--", linewidth=1.2, label="setpoint")
    change = change_step(config, int(config.n_steps))
    if change is not None:
        axes[1].axvline(float(change) * float(config.dt), color="#777777", linestyle=":", linewidth=1.0, label="plant/noise change")
    axes[1].set_title("Closed-loop output")
    axes[1].set_ylabel("y")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    for key, rollout in rollouts.items():
        axes[2].plot(rollout["t"], rollout["e"], color=colors[key], linewidth=1.2, label=labels[key])
    axes[2].axhline(0.0, color="#000000", linewidth=0.8)
    axes[2].set_title("Tracking error")
    axes[2].set_ylabel("r - y")
    axes[2].grid(True, alpha=0.3)

    for key, rollout in rollouts.items():
        axes[3].plot(rollout["t"], rollout["u"], color=colors[key], linewidth=1.1, label=labels[key])
    axes[3].axhline(float(config.u_max), color="#777777", linestyle="--", linewidth=0.8)
    axes[3].axhline(float(config.u_min), color="#777777", linestyle="--", linewidth=0.8)
    axes[3].set_title("Control signal")
    axes[3].set_ylabel("u")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="best")

    for key in ("plain_window", "freq_window"):
        if key not in rollouts:
            continue
        rollout = rollouts[key]
        axes[4].plot(rollout["t"], rollout["kp"], color=colors[key], linewidth=1.2, label=f"{labels[key]} Kp")
        axes[4].plot(rollout["t"], rollout["ki"], color=colors[key], linestyle="--", linewidth=1.2, label=f"{labels[key]} Ki")
        axes[4].plot(rollout["t"], rollout["kd"], color=colors[key], linestyle=":", linewidth=1.2, label=f"{labels[key]} Kd")
    axes[4].set_title("Online gain evolution")
    axes[4].set_xlabel("time [s]")
    axes[4].set_ylabel("PID gains")
    axes[4].grid(True, alpha=0.3)
    handles, _ = axes[4].get_legend_handles_labels()
    if handles:
        axes[4].legend(loc="best", ncol=2, fontsize=8)

    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def serialize_candidate(item: dict | None) -> dict | None:
    if item is None:
        return None
    out = {}
    for key, value in item.items():
        if isinstance(value, np.ndarray):
            out[key] = value.astype(float).tolist()
        elif isinstance(value, np.generic):
            out[key] = value.item()
        else:
            out[key] = value
    return out


def serialize_identification(result: dict) -> dict:
    return {
        "ok": bool(result.get("ok", False)),
        "reason": result.get("reason"),
        "coherence": none_or_float(result.get("coherence")),
        "usable_points": int(result.get("usable_points", 0)),
        "w_rad_s": np.asarray(result.get("w", np.array([])), dtype=float).tolist(),
        "f_hz": (np.asarray(result.get("w", np.array([])), dtype=float) / (2.0 * np.pi)).tolist(),
        "P_hat_mag": np.abs(np.asarray(result.get("P_hat", np.array([])), dtype=complex)).tolist(),
        "coherence_curve": np.asarray(result.get("coherence_curve", np.array([])), dtype=float).tolist(),
        "oscillation": result.get("oscillation", {}),
        "fundamental": result.get("fundamental", {}),
    }


def none_or_float(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    return value


def main() -> None:
    config = build_config(parse_args())
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ident_rollout, ident_result = run_best_identification(config)
    candidates = generate_prior_candidates(ident_result, config)
    selected = choose_prior(candidates)
    prior_gains = np.asarray(selected["gains"], dtype=np.float32)
    fixed_rollout = rollout_fixed_pid(config, prior_gains, seed_offset=3000)

    rollouts = {
        "fixed_prior": fixed_rollout,
    }
    histories: dict[str, list[dict]] = {}

    if bool(config.run_baseline):
        baseline_gains = np.asarray([config.baseline_kp, config.baseline_ki, config.baseline_kd], dtype=np.float32)
        rollouts["baseline"] = rollout_fixed_pid(config, baseline_gains, seed_offset=3000)
    if bool(config.run_plain_window):
        plain_rollout, plain_history = rollout_window_pid(
            config,
            prior_gains,
            use_frequency_prior_constraints=False,
            seed_offset=3000,
        )
        rollouts["plain_window"] = plain_rollout
        histories["plain_window"] = plain_history
    if bool(config.run_frequency_constrained_window):
        freq_rollout, freq_history = rollout_window_pid(
            config,
            prior_gains,
            use_frequency_prior_constraints=True,
            seed_offset=3000,
        )
        rollouts["freq_window"] = freq_rollout
        histories["freq_window"] = freq_history

    plot_path = out_dir / "fourth_order_prior_window.png"
    save_plot(
        identification_rollout=ident_rollout,
        rollouts=rollouts,
        histories=histories,
        config=config,
        out_path=plot_path,
    )
    save_candidate_csv(candidates, out_dir / "prior_candidates.csv")
    if "plain_window" in histories:
        write_event_csv(histories["plain_window"], out_dir / "plain_window_events.csv")
    if "freq_window" in histories:
        write_event_csv(histories["freq_window"], out_dir / "freq_constrained_events.csv")

    summary = {
        "method": "fourth-order flexible-mode plant with relay FRF prior and window PID tuning",
        "plant": {
            "transfer_form": "G_low(s) * G_flex(s) * exp(-delay*s)",
            "G_low": "numerator / (a2*s^2 + a1*s + a0)",
            "G_flex": "flex_omega^2 / (s^2 + 2*zeta*flex_omega*s + flex_omega^2)",
        },
        "config": asdict(config),
        "identification": serialize_identification(ident_result),
        "selected_prior_candidate": serialize_candidate(selected),
        "selected_prior_gains": [float(x) for x in prior_gains],
        "metrics": {key: metric_summary(value) for key, value in rollouts.items()},
        "plot_path": str(plot_path),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(json_safe(summary), indent=2), encoding="utf-8")

    print("=== Fourth-order frequency prior + window PID ===")
    print(
        f"FRF identification: ok={ident_result.get('ok')}, "
        f"coherence={none_or_float(ident_result.get('coherence'))}, "
        f"usable_points={ident_result.get('usable_points')}"
    )
    print(
        "Selected prior: "
        f"Kp={prior_gains[0]:.4f}, Ki={prior_gains[1]:.4f}, Kd={prior_gains[2]:.4f}, "
        f"source={selected.get('source')}, style={selected.get('style_label')}"
    )
    for key, rollout in rollouts.items():
        metrics = metric_summary(rollout)
        print(
            f"{key}: iae={metrics['iae']:.3f}, last20={metrics['last20_mean_abs_error']:.3f}, "
            f"overshoot={metrics['overshoot']:.3f}, final_gains="
            f"({metrics['final_kp']:.3f}, {metrics['final_ki']:.3f}, {metrics['final_kd']:.3f})"
        )
    print(f"Saved plot: {plot_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
