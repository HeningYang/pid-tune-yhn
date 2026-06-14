from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from srail_env.pid import PIDConfig, PIDController
from srail_env.plant import SecondOrderDelayPlant, SecondOrderDelayPlantConfig


@dataclass
class WindowPIDTunerConfig:
    dt: float = 0.1
    numerator: float = 0.3
    a2: float = 25.0
    a1: float = 10.0
    a0: float = 1.0
    delay_seconds: float = 3.0
    setpoint: float = 7.5
    setpoint_after: float | None = None
    setpoint_switch_fraction: float = 0.5
    disturbance_std: float = 0.0
    disturbance_std_after: float | None = None
    disturbance_std_change_fraction: float = 0.5
    seed: int = 0

    n_steps: int = 1200
    init_kp: float = 6.6361589431762695
    init_ki: float = 0.5278228521347046
    init_kd: float = 0.05
    baseline_kp: float = 4.0
    baseline_ki: float = 0.8
    baseline_kd: float = 1.2

    kp_min: float = 0.0
    kp_max: float = 15.0
    ki_min: float = 0.0
    ki_max: float = 15.0
    kd_min: float = 0.0
    kd_max: float = 10.0
    u_min: float = -50.0
    u_max: float = 50.0
    i_min: float = -80.0
    i_max: float = 80.0
    derivative_on_measurement: bool = True

    load_disturbance: float = 0.0
    load_disturbance_fraction: float = 0.65
    plant_gain_scale: float = 1.0
    plant_gain_scale_after: float | None = None
    a2_scale_after: float | None = None
    a1_scale_after: float | None = None
    a0_scale_after: float | None = None
    plant_change_fraction: float = 0.5

    window_seconds: float = 10.0
    update_seconds: float = 5.0
    min_window_seconds: float = 10.0
    update_smoothing: float = 0.85
    rollback_blend: float = 0.75

    max_delta_kp: float = 0.55
    max_delta_ki: float = 0.12
    max_delta_kd: float = 0.06
    kp_step_fraction: float = 0.08
    ki_step_fraction: float = 0.16
    kd_step_fraction: float = 0.35
    min_kp_step: float = 0.08
    min_ki_step: float = 0.012
    min_kd_step: float = 0.008

    good_avg_error_ratio: float = 0.045
    good_steady_error_ratio: float = 0.035
    slow_avg_error_ratio: float = 0.09
    steady_error_ratio: float = 0.055
    overshoot_pct_threshold: float = 8.0
    good_overshoot_pct: float = 4.0
    oscillation_crossings: int = 3
    zero_deadband_ratio: float = 0.01
    history_worse_ratio: float = 1.05
    rollback_score_ratio: float = 1.35
    min_history_for_rollback: int = 2

    use_startup_guard: bool = True
    startup_guard_max_seconds: float = 45.0
    startup_release_avg_error_ratio: float = 0.08
    startup_release_steady_error_ratio: float = 0.06
    startup_release_overshoot_pct: float = 6.0
    startup_guard_overshoot_action_pct: float = 12.0

    use_frequency_prior_constraints: bool = False
    kp_trust_min_scale: float = 0.70
    kp_trust_max_scale: float = 1.70
    ki_kp_ratio_min_scale: float = 0.45
    ki_kp_ratio_max_scale: float = 2.20
    kd_kp_ratio_min_scale: float = 0.35
    kd_kp_ratio_max_scale: float = 2.50
    saturation_mean_u_ratio: float = 0.88
    saturation_sample_ratio: float = 0.10
    high_freq_energy_threshold: float = 0.35
    sustained_bias_same_sign_ratio: float = 0.75
    setpoint_transition_guard_seconds: float = 20.0
    setpoint_transition_ki_scale: float = 0.65
    operating_transition_guard_seconds: float = 20.0

    out_dir: str = "artifacts/window_pid_tuner"


PROBLEM_TO_CODE = {
    "GOOD": 0,
    "SLOW_RESPONSE": 1,
    "STEADY_STATE_ERROR": 2,
    "OVERSHOOTING": 3,
    "OSCILLATING": 4,
    "ROLLBACK": 5,
    "ACTUATOR_LIMITED": 6,
    "STARTUP_GUARD": 7,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a rolling-window outer-loop PID tuner. The tuner evaluates recent "
            "closed-loop behavior and updates PID gains at a slower time scale."
        )
    )
    parser.add_argument("--out-dir", type=str, default=WindowPIDTunerConfig.out_dir)
    parser.add_argument("--n-steps", type=int, default=WindowPIDTunerConfig.n_steps)
    parser.add_argument("--seed", type=int, default=WindowPIDTunerConfig.seed)
    parser.add_argument("--dt", type=float, default=WindowPIDTunerConfig.dt)
    parser.add_argument("--numerator", type=float, default=WindowPIDTunerConfig.numerator)
    parser.add_argument("--a2", type=float, default=WindowPIDTunerConfig.a2)
    parser.add_argument("--a1", type=float, default=WindowPIDTunerConfig.a1)
    parser.add_argument("--a0", type=float, default=WindowPIDTunerConfig.a0)
    parser.add_argument("--delay-seconds", type=float, default=WindowPIDTunerConfig.delay_seconds)
    parser.add_argument("--setpoint", type=float, default=WindowPIDTunerConfig.setpoint)
    parser.add_argument("--setpoint-after", type=float, default=None)
    parser.add_argument("--setpoint-switch-fraction", type=float, default=WindowPIDTunerConfig.setpoint_switch_fraction)
    parser.add_argument("--disturbance-std", type=float, default=WindowPIDTunerConfig.disturbance_std)
    parser.add_argument("--disturbance-std-after", type=float, default=None)
    parser.add_argument("--disturbance-std-change-fraction", type=float, default=WindowPIDTunerConfig.disturbance_std_change_fraction)
    parser.add_argument("--load-disturbance", type=float, default=WindowPIDTunerConfig.load_disturbance)
    parser.add_argument("--load-disturbance-fraction", type=float, default=WindowPIDTunerConfig.load_disturbance_fraction)
    parser.add_argument("--plant-gain-scale", type=float, default=WindowPIDTunerConfig.plant_gain_scale)
    parser.add_argument("--plant-gain-scale-after", type=float, default=None)
    parser.add_argument("--a2-scale-after", type=float, default=None)
    parser.add_argument("--a1-scale-after", type=float, default=None)
    parser.add_argument("--a0-scale-after", type=float, default=None)
    parser.add_argument("--plant-change-fraction", type=float, default=WindowPIDTunerConfig.plant_change_fraction)
    parser.add_argument("--window-seconds", type=float, default=WindowPIDTunerConfig.window_seconds)
    parser.add_argument("--update-seconds", type=float, default=WindowPIDTunerConfig.update_seconds)
    parser.add_argument("--min-window-seconds", type=float, default=WindowPIDTunerConfig.min_window_seconds)
    parser.add_argument("--init-kp", type=float, default=WindowPIDTunerConfig.init_kp)
    parser.add_argument("--init-ki", type=float, default=WindowPIDTunerConfig.init_ki)
    parser.add_argument("--init-kd", type=float, default=WindowPIDTunerConfig.init_kd)
    parser.add_argument("--disable-startup-guard", action="store_true")
    parser.add_argument("--startup-guard-max-seconds", type=float, default=WindowPIDTunerConfig.startup_guard_max_seconds)
    parser.add_argument("--startup-release-avg-error-ratio", type=float, default=WindowPIDTunerConfig.startup_release_avg_error_ratio)
    parser.add_argument("--startup-release-steady-error-ratio", type=float, default=WindowPIDTunerConfig.startup_release_steady_error_ratio)
    parser.add_argument("--startup-release-overshoot-pct", type=float, default=WindowPIDTunerConfig.startup_release_overshoot_pct)
    parser.add_argument("--startup-guard-overshoot-action-pct", type=float, default=WindowPIDTunerConfig.startup_guard_overshoot_action_pct)
    parser.add_argument("--use-frequency-prior-constraints", action="store_true")
    parser.add_argument("--kp-trust-min-scale", type=float, default=WindowPIDTunerConfig.kp_trust_min_scale)
    parser.add_argument("--kp-trust-max-scale", type=float, default=WindowPIDTunerConfig.kp_trust_max_scale)
    parser.add_argument("--ki-kp-ratio-min-scale", type=float, default=WindowPIDTunerConfig.ki_kp_ratio_min_scale)
    parser.add_argument("--ki-kp-ratio-max-scale", type=float, default=WindowPIDTunerConfig.ki_kp_ratio_max_scale)
    parser.add_argument("--kd-kp-ratio-min-scale", type=float, default=WindowPIDTunerConfig.kd_kp_ratio_min_scale)
    parser.add_argument("--kd-kp-ratio-max-scale", type=float, default=WindowPIDTunerConfig.kd_kp_ratio_max_scale)
    parser.add_argument("--saturation-mean-u-ratio", type=float, default=WindowPIDTunerConfig.saturation_mean_u_ratio)
    parser.add_argument("--saturation-sample-ratio", type=float, default=WindowPIDTunerConfig.saturation_sample_ratio)
    parser.add_argument("--high-freq-energy-threshold", type=float, default=WindowPIDTunerConfig.high_freq_energy_threshold)
    parser.add_argument("--setpoint-transition-guard-seconds", type=float, default=WindowPIDTunerConfig.setpoint_transition_guard_seconds)
    parser.add_argument("--setpoint-transition-ki-scale", type=float, default=WindowPIDTunerConfig.setpoint_transition_ki_scale)
    parser.add_argument("--operating-transition-guard-seconds", type=float, default=WindowPIDTunerConfig.operating_transition_guard_seconds)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> WindowPIDTunerConfig:
    return WindowPIDTunerConfig(
        dt=float(args.dt),
        numerator=float(args.numerator),
        a2=float(args.a2),
        a1=float(args.a1),
        a0=float(args.a0),
        delay_seconds=float(args.delay_seconds),
        setpoint=float(args.setpoint),
        setpoint_after=None if args.setpoint_after is None else float(args.setpoint_after),
        setpoint_switch_fraction=float(args.setpoint_switch_fraction),
        disturbance_std=float(args.disturbance_std),
        disturbance_std_after=None if args.disturbance_std_after is None else float(args.disturbance_std_after),
        disturbance_std_change_fraction=float(args.disturbance_std_change_fraction),
        load_disturbance=float(args.load_disturbance),
        load_disturbance_fraction=float(args.load_disturbance_fraction),
        plant_gain_scale=float(args.plant_gain_scale),
        plant_gain_scale_after=None if args.plant_gain_scale_after is None else float(args.plant_gain_scale_after),
        a2_scale_after=None if args.a2_scale_after is None else float(args.a2_scale_after),
        a1_scale_after=None if args.a1_scale_after is None else float(args.a1_scale_after),
        a0_scale_after=None if args.a0_scale_after is None else float(args.a0_scale_after),
        plant_change_fraction=float(args.plant_change_fraction),
        seed=int(args.seed),
        n_steps=int(args.n_steps),
        window_seconds=float(args.window_seconds),
        update_seconds=float(args.update_seconds),
        min_window_seconds=float(args.min_window_seconds),
        init_kp=float(args.init_kp),
        init_ki=float(args.init_ki),
        init_kd=float(args.init_kd),
        use_startup_guard=not bool(args.disable_startup_guard),
        startup_guard_max_seconds=float(args.startup_guard_max_seconds),
        startup_release_avg_error_ratio=float(args.startup_release_avg_error_ratio),
        startup_release_steady_error_ratio=float(args.startup_release_steady_error_ratio),
        startup_release_overshoot_pct=float(args.startup_release_overshoot_pct),
        startup_guard_overshoot_action_pct=float(args.startup_guard_overshoot_action_pct),
        use_frequency_prior_constraints=bool(args.use_frequency_prior_constraints),
        kp_trust_min_scale=float(args.kp_trust_min_scale),
        kp_trust_max_scale=float(args.kp_trust_max_scale),
        ki_kp_ratio_min_scale=float(args.ki_kp_ratio_min_scale),
        ki_kp_ratio_max_scale=float(args.ki_kp_ratio_max_scale),
        kd_kp_ratio_min_scale=float(args.kd_kp_ratio_min_scale),
        kd_kp_ratio_max_scale=float(args.kd_kp_ratio_max_scale),
        saturation_mean_u_ratio=float(args.saturation_mean_u_ratio),
        saturation_sample_ratio=float(args.saturation_sample_ratio),
        high_freq_energy_threshold=float(args.high_freq_energy_threshold),
        setpoint_transition_guard_seconds=float(args.setpoint_transition_guard_seconds),
        setpoint_transition_ki_scale=float(args.setpoint_transition_ki_scale),
        operating_transition_guard_seconds=float(args.operating_transition_guard_seconds),
        out_dir=str(args.out_dir),
    )


def build_plant_config(config: WindowPIDTunerConfig) -> SecondOrderDelayPlantConfig:
    return SecondOrderDelayPlantConfig(
        dt=float(config.dt),
        delay_seconds=float(config.delay_seconds),
        numerator=float(config.numerator) * float(config.plant_gain_scale),
        a2=float(config.a2),
        a1=float(config.a1),
        a0=float(config.a0),
        y0=0.0,
        ydot0=0.0,
    )


def build_pid_config(config: WindowPIDTunerConfig) -> PIDConfig:
    return PIDConfig(
        dt=float(config.dt),
        u_min=float(config.u_min),
        u_max=float(config.u_max),
        i_min=float(config.i_min),
        i_max=float(config.i_max),
        derivative_on_measurement=bool(config.derivative_on_measurement),
    )


def fraction_to_step(fraction: float, n_steps: int) -> int:
    return int(np.clip(round(float(fraction) * int(n_steps)), 0, int(n_steps)))


def build_setpoint_profile(config: WindowPIDTunerConfig, n_steps: int) -> np.ndarray:
    r = np.full(int(n_steps), float(config.setpoint), dtype=np.float32)
    switch_step = setpoint_change_step(config, n_steps)
    if switch_step is not None:
        r[switch_step:] = float(config.setpoint_after)
    return r


def setpoint_change_step(config: WindowPIDTunerConfig, n_steps: int) -> int | None:
    if config.setpoint_after is None:
        return None
    if abs(float(config.setpoint_after) - float(config.setpoint)) <= 1e-9:
        return None
    return fraction_to_step(config.setpoint_switch_fraction, n_steps)


def build_load_disturbance_profile(config: WindowPIDTunerConfig, n_steps: int) -> np.ndarray:
    d = np.zeros(int(n_steps), dtype=np.float32)
    start_step = load_disturbance_change_step(config, n_steps)
    if start_step is not None:
        d[start_step:] = float(config.load_disturbance)
    return d


def load_disturbance_change_step(config: WindowPIDTunerConfig, n_steps: int) -> int | None:
    if abs(float(config.load_disturbance)) <= 1e-12:
        return None
    return fraction_to_step(config.load_disturbance_fraction, n_steps)


def build_measurement_noise_std_profile(config: WindowPIDTunerConfig, n_steps: int) -> np.ndarray:
    sigma = np.full(int(n_steps), float(config.disturbance_std), dtype=np.float32)
    start_step = measurement_noise_change_step(config, n_steps)
    if start_step is not None:
        sigma[start_step:] = float(config.disturbance_std_after)
    return sigma


def measurement_noise_change_step(config: WindowPIDTunerConfig, n_steps: int) -> int | None:
    if config.disturbance_std_after is None:
        return None
    if abs(float(config.disturbance_std_after) - float(config.disturbance_std)) <= 1e-12:
        return None
    return fraction_to_step(config.disturbance_std_change_fraction, n_steps)


def plant_change_step(config: WindowPIDTunerConfig, n_steps: int) -> int | None:
    has_change = any(
        value is not None
        for value in (
            config.plant_gain_scale_after,
            config.a2_scale_after,
            config.a1_scale_after,
            config.a0_scale_after,
        )
    )
    if not has_change:
        return None
    return fraction_to_step(config.plant_change_fraction, n_steps)


def operating_condition_change_steps(config: WindowPIDTunerConfig, n_steps: int) -> list[int]:
    steps = [
        plant_change_step(config, n_steps),
        load_disturbance_change_step(config, n_steps),
        measurement_noise_change_step(config, n_steps),
    ]
    return sorted({int(step) for step in steps if step is not None})


def apply_plant_parameter_scales(plant: SecondOrderDelayPlant, *, config: WindowPIDTunerConfig) -> None:
    numerator_scale = (
        float(config.plant_gain_scale)
        if config.plant_gain_scale_after is None
        else float(config.plant_gain_scale_after)
    )
    a2_scale = 1.0 if config.a2_scale_after is None else float(config.a2_scale_after)
    a1_scale = 1.0 if config.a1_scale_after is None else float(config.a1_scale_after)
    a0_scale = 1.0 if config.a0_scale_after is None else float(config.a0_scale_after)

    plant.config.numerator = float(config.numerator) * numerator_scale
    plant.config.a2 = float(config.a2) * a2_scale
    plant.config.a1 = float(config.a1) * a1_scale
    plant.config.a0 = float(config.a0) * a0_scale
    plant.A = np.array(
        [[0.0, 1.0], [-(plant.config.a0 / plant.config.a2), -(plant.config.a1 / plant.config.a2)]],
        dtype=float,
    )
    plant.B = np.array([0.0, plant.config.numerator / plant.config.a2], dtype=float)


def gain_bounds(config: WindowPIDTunerConfig) -> tuple[np.ndarray, np.ndarray]:
    lower = np.asarray([config.kp_min, config.ki_min, config.kd_min], dtype=np.float32)
    upper = np.asarray([config.kp_max, config.ki_max, config.kd_max], dtype=np.float32)
    return lower, upper


def metrics_summary(rollout: dict) -> dict:
    keys = ["mse", "ise", "iae", "overshoot", "terminal_error", "final_y", "final_u", "max_abs_u", "max_abs_y"]
    return {key: float(rollout[key]) for key in keys}


def finalize_rollout(
    *,
    t: np.ndarray,
    r: np.ndarray,
    y: np.ndarray,
    y_meas: np.ndarray,
    u: np.ndarray,
    e: np.ndarray,
    kp: np.ndarray,
    ki: np.ndarray,
    kd: np.ndarray,
    gains: np.ndarray,
    load_disturbance: np.ndarray,
    update_flag: np.ndarray | None = None,
    problem_code: np.ndarray | None = None,
) -> dict:
    dt = float(t[1] - t[0]) if len(t) >= 2 else 0.0
    return {
        "t": t,
        "r": r,
        "y": y,
        "y_meas": y_meas,
        "u": u,
        "e": e,
        "kp": kp,
        "ki": ki,
        "kd": kd,
        "gains": np.asarray(gains, dtype=np.float32),
        "load_disturbance": load_disturbance,
        "update_flag": np.zeros_like(t, dtype=np.float32) if update_flag is None else update_flag,
        "problem_code": np.zeros_like(t, dtype=np.float32) if problem_code is None else problem_code,
        "mse": float(np.mean(e**2)),
        "ise": float(np.sum(e**2) * dt),
        "iae": float(np.sum(np.abs(e)) * dt),
        "overshoot": float(np.max(np.maximum(y - r, 0.0))) if len(y) else 0.0,
        "terminal_error": float(e[-1]) if len(e) else 0.0,
        "final_y": float(y[-1]) if len(y) else 0.0,
        "final_u": float(u[-1]) if len(u) else 0.0,
        "max_abs_u": float(np.max(np.abs(u))) if len(u) else 0.0,
        "max_abs_y": float(np.max(np.abs(y))) if len(y) else 0.0,
    }


def count_zero_crossings(error: np.ndarray, deadband: float) -> int:
    e = np.asarray(error, dtype=float).reshape(-1)
    if len(e) < 2:
        return 0
    signs = np.sign(e)
    signs[np.abs(e) <= float(deadband)] = 0.0
    nonzero = signs[signs != 0.0]
    if len(nonzero) < 2:
        return 0
    return int(np.sum(nonzero[:-1] * nonzero[1:] < 0.0))


def compute_window_metrics(
    *,
    t: np.ndarray,
    r: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    e: np.ndarray,
    config: WindowPIDTunerConfig,
) -> dict:
    r = np.asarray(r, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    u = np.asarray(u, dtype=float).reshape(-1)
    e = np.asarray(e, dtype=float).reshape(-1)
    t = np.asarray(t, dtype=float).reshape(-1)
    if len(e) == 0:
        raise ValueError("Window must contain at least one sample.")

    tail_start = int(np.floor(0.8 * len(e)))
    tail_start = int(np.clip(tail_start, 0, max(0, len(e) - 1)))
    first_count = max(1, int(round(0.2 * len(e))))
    tail = e[tail_start:]
    duration = max(float(t[-1] - t[0]) if len(t) >= 2 else float(config.dt), float(config.dt))
    setpoint_scale = max(float(np.max(np.abs(r))) if len(r) else 0.0, 1.0)
    deadband = float(config.zero_deadband_ratio) * setpoint_scale
    setpoint_delta_abs = float(np.max(r) - np.min(r)) if len(r) else 0.0
    setpoint_delta_ratio = float(setpoint_delta_abs / max(setpoint_scale, 1e-6))
    setpoint_changed_in_window = bool(setpoint_delta_abs > max(1e-6, deadband))

    avg_error = float(np.mean(np.abs(e)))
    max_error = float(np.max(np.abs(e)))
    overshoot_abs = float(np.max(np.maximum(y - r, 0.0))) if len(y) else 0.0
    overshoot_pct = float(100.0 * overshoot_abs / max(setpoint_scale, 1e-6))
    steady_state_error = float(np.mean(np.abs(tail)))
    zero_crossings = count_zero_crossings(e, deadband=deadband)
    head_abs_error = float(np.mean(np.abs(e[:first_count])))
    tail_abs_error = float(np.mean(np.abs(tail)))
    improvement_ratio = float((head_abs_error - tail_abs_error) / max(head_abs_error, 1e-6))
    mean_error = float(np.mean(e))
    tail_mean_error = float(np.mean(tail))
    same_sign_ratio = float(abs(mean_error) / max(avg_error, 1e-6))
    control_activity = float(np.std(u)) if len(u) else 0.0
    u_limit = max(abs(float(config.u_min)), abs(float(config.u_max)), 1e-6)
    mean_abs_u_ratio = float(np.mean(np.abs(u)) / u_limit) if len(u) else 0.0
    saturation_ratio = float(np.mean(np.abs(u) >= 0.98 * u_limit)) if len(u) else 0.0
    high_freq_error_ratio = compute_high_freq_energy_ratio(e)
    score = float(avg_error + 0.7 * steady_state_error + 0.35 * overshoot_abs + 0.02 * zero_crossings * setpoint_scale)

    return {
        "avg_error": avg_error,
        "max_error": max_error,
        "overshoot_abs": overshoot_abs,
        "overshoot_pct": overshoot_pct,
        "steady_state_error": steady_state_error,
        "zero_crossings": int(zero_crossings),
        "head_abs_error": head_abs_error,
        "tail_abs_error": tail_abs_error,
        "improvement_ratio": improvement_ratio,
        "mean_error": mean_error,
        "tail_mean_error": tail_mean_error,
        "same_sign_ratio": same_sign_ratio,
        "control_activity": control_activity,
        "mean_abs_u_ratio": mean_abs_u_ratio,
        "saturation_ratio": saturation_ratio,
        "high_freq_error_ratio": high_freq_error_ratio,
        "setpoint_scale": setpoint_scale,
        "setpoint_delta_abs": setpoint_delta_abs,
        "setpoint_delta_ratio": setpoint_delta_ratio,
        "setpoint_changed_in_window": setpoint_changed_in_window,
        "score": score,
    }


def compute_high_freq_energy_ratio(signal: np.ndarray) -> float:
    x = np.asarray(signal, dtype=float).reshape(-1)
    if len(x) < 8:
        return 0.0
    x = x - float(np.mean(x))
    spectrum = np.fft.rfft(x)
    power = np.abs(spectrum) ** 2
    if len(power) <= 2:
        return 0.0
    power[0] = 0.0
    total = float(np.sum(power))
    if total <= 1e-12:
        return 0.0
    split = max(1, int(np.floor(0.35 * len(power))))
    high = float(np.sum(power[split:]))
    return float(np.clip(high / total, 0.0, 1.0))


def classify_window(metrics: dict, config: WindowPIDTunerConfig) -> str:
    scale = max(float(metrics["setpoint_scale"]), 1.0)
    avg_ratio = float(metrics["avg_error"]) / scale
    max_ratio = float(metrics["max_error"]) / scale
    steady_ratio = float(metrics["steady_state_error"]) / scale
    overshoot_pct = float(metrics["overshoot_pct"])
    zero_crossings = int(metrics["zero_crossings"])
    improvement_ratio = float(metrics["improvement_ratio"])
    same_sign_ratio = float(metrics["same_sign_ratio"])
    mean_abs_u_ratio = float(metrics.get("mean_abs_u_ratio", 0.0))
    saturation_ratio = float(metrics.get("saturation_ratio", 0.0))

    oscillating = zero_crossings >= int(config.oscillation_crossings) and avg_ratio > 0.02
    actuator_limited = (
        config.use_frequency_prior_constraints
        and steady_ratio >= float(config.steady_error_ratio)
        and same_sign_ratio >= float(config.sustained_bias_same_sign_ratio)
        and (
            mean_abs_u_ratio >= float(config.saturation_mean_u_ratio)
            or saturation_ratio >= float(config.saturation_sample_ratio)
        )
    )
    overshooting = overshoot_pct >= float(config.overshoot_pct_threshold)
    good = (
        avg_ratio <= float(config.good_avg_error_ratio)
        and steady_ratio <= float(config.good_steady_error_ratio)
        and overshoot_pct <= float(config.good_overshoot_pct)
        and zero_crossings <= 2
    )
    steady_error = steady_ratio >= float(config.steady_error_ratio) and improvement_ratio < 0.35
    fine_steady_error = (
        steady_ratio >= float(config.good_steady_error_ratio)
        and overshoot_pct <= float(config.good_overshoot_pct)
        and zero_crossings <= 1
        and same_sign_ratio >= float(config.sustained_bias_same_sign_ratio)
    )
    slow_response = (
        (avg_ratio >= float(config.slow_avg_error_ratio) or max_ratio >= 0.18)
        and overshoot_pct < float(config.overshoot_pct_threshold)
        and zero_crossings <= 2
        and same_sign_ratio >= 0.45
    )

    if oscillating:
        return "OSCILLATING"
    if actuator_limited:
        return "ACTUATOR_LIMITED"
    if overshooting:
        return "OVERSHOOTING"
    if good:
        return "GOOD"
    if fine_steady_error:
        return "STEADY_STATE_ERROR"
    if steady_error:
        return "STEADY_STATE_ERROR"
    if slow_response:
        return "SLOW_RESPONSE"
    if steady_ratio >= float(config.steady_error_ratio):
        return "STEADY_STATE_ERROR"
    if avg_ratio >= float(config.good_avg_error_ratio):
        return "SLOW_RESPONSE"
    return "GOOD"


def gain_step_sizes(gains: np.ndarray, config: WindowPIDTunerConfig) -> np.ndarray:
    kp, ki, kd = [float(x) for x in gains]
    kp_step = min(float(config.max_delta_kp), max(float(config.min_kp_step), abs(kp) * float(config.kp_step_fraction)))
    ki_step = min(float(config.max_delta_ki), max(float(config.min_ki_step), abs(ki) * float(config.ki_step_fraction)))
    kd_step = min(float(config.max_delta_kd), max(float(config.min_kd_step), abs(kd) * float(config.kd_step_fraction)))
    return np.asarray([kp_step, ki_step, kd_step], dtype=np.float32)


def proposed_delta_for_problem(problem: str, gains: np.ndarray, metrics: dict, config: WindowPIDTunerConfig) -> tuple[str, np.ndarray]:
    step = gain_step_sizes(gains, config)
    delta = np.zeros(3, dtype=np.float32)

    if problem == "SLOW_RESPONSE":
        action = "INCREASE_P"
        delta[0] = step[0]
    elif problem == "STEADY_STATE_ERROR":
        action = "INCREASE_I"
        delta[1] = step[1]
    elif problem == "OVERSHOOTING":
        action = "REDUCE_OVERSHOOT"
        delta[0] = -step[0]
        delta[1] = -0.35 * step[1]
        delta[2] = 0.50 * step[2]
    elif problem == "OSCILLATING":
        action = "DAMP_OSCILLATION"
        delta[0] = -step[0]
        delta[1] = -step[1]
        delta[2] = step[2]
    elif problem == "ACTUATOR_LIMITED":
        action = "FREEZE_PI_AT_LIMIT"
        delta[2] = 0.25 * step[2]
    else:
        action = "DONE"

    if problem == "SLOW_RESPONSE":
        steady_ratio = float(metrics["steady_state_error"]) / max(float(metrics["setpoint_scale"]), 1.0)
        if steady_ratio > 1.5 * float(config.steady_error_ratio):
            delta[1] = 0.25 * step[1]

    return action, delta.astype(np.float32)


def close_previous_history_event(history: list[dict], current_score: float, config: WindowPIDTunerConfig) -> None:
    if not history:
        return
    last = history[-1]
    if "score_after" in last:
        return
    score_before = float(last["score_before"])
    last["score_after"] = float(current_score)
    last["improved"] = bool(current_score <= score_before / float(config.history_worse_ratio))
    last["worse"] = bool(current_score >= score_before * float(config.history_worse_ratio))


def recent_failed_action_count(history: list[dict], action: str, limit: int = 4) -> int:
    action_base = str(action)
    count = 0
    for item in history[-int(limit) :]:
        if str(item.get("action_base")) == action_base and bool(item.get("worse", False)):
            count += 1
    return count


def base_action_name(action: str) -> str:
    name = str(action)
    changed = True
    while changed:
        changed = False
        for suffix in ("_VERY_CAUTIOUS", "_CAUTIOUS", "_SETPOINT_GUARD", "_STARTUP_GUARD"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                changed = True
    return name


def is_sustained_bias(metrics: dict, config: WindowPIDTunerConfig) -> bool:
    scale = max(float(metrics.get("setpoint_scale", 1.0)), 1.0)
    steady_ratio = float(metrics.get("steady_state_error", 0.0)) / scale
    return bool(
        steady_ratio >= float(config.steady_error_ratio)
        and float(metrics.get("same_sign_ratio", 0.0)) >= float(config.sustained_bias_same_sign_ratio)
        and int(metrics.get("zero_crossings", 0)) <= 1
    )


def startup_guard_release_ready(metrics: dict, config: WindowPIDTunerConfig) -> bool:
    scale = max(float(metrics.get("setpoint_scale", 1.0)), 1.0)
    avg_ratio = float(metrics.get("avg_error", 0.0)) / scale
    steady_ratio = float(metrics.get("steady_state_error", 0.0)) / scale
    return bool(
        avg_ratio <= float(config.startup_release_avg_error_ratio)
        and steady_ratio <= float(config.startup_release_steady_error_ratio)
        and float(metrics.get("overshoot_pct", 0.0)) <= float(config.startup_release_overshoot_pct)
        and int(metrics.get("zero_crossings", 0)) <= 2
    )


def setpoint_transition_guard_active(*, step: int, switch_step: int | None, metrics: dict, config: WindowPIDTunerConfig) -> tuple[bool, float]:
    if switch_step is None:
        return bool(metrics.get("setpoint_changed_in_window", False)), float("nan")

    age = (int(step) - int(switch_step)) * float(config.dt)
    in_time_guard = 0.0 <= age <= float(config.setpoint_transition_guard_seconds)
    active = bool(metrics.get("setpoint_changed_in_window", False) or in_time_guard)
    return active, float(age)


def operating_transition_guard_active(*, step: int, switch_steps: list[int], config: WindowPIDTunerConfig) -> tuple[bool, float]:
    active_ages = [
        (int(step) - int(switch_step)) * float(config.dt)
        for switch_step in switch_steps
        if 0.0 <= (int(step) - int(switch_step)) * float(config.dt) <= float(config.operating_transition_guard_seconds)
    ]
    if not active_ages:
        return False, float("nan")
    return True, float(min(active_ages))


def apply_frequency_prior_constraints(
    *,
    gains: np.ndarray,
    candidate_gains: np.ndarray,
    smoothed_delta: np.ndarray,
    problem: str,
    metrics: dict,
    config: WindowPIDTunerConfig,
) -> tuple[np.ndarray, np.ndarray, dict]:
    if not bool(config.use_frequency_prior_constraints):
        return candidate_gains.astype(np.float32), smoothed_delta.astype(np.float32), {
            "frequency_constraint_active": False,
            "actuator_guard_active": False,
            "high_freq_guard_active": False,
            "ratio_projection_active": False,
        }

    current = np.asarray(gains, dtype=np.float32)
    candidate = np.asarray(candidate_gains, dtype=np.float32).copy()
    prior = np.asarray([config.init_kp, config.init_ki, config.init_kd], dtype=np.float32)
    lower, upper = gain_bounds(config)

    u_limited = (
        float(metrics.get("mean_abs_u_ratio", 0.0)) >= float(config.saturation_mean_u_ratio)
        or float(metrics.get("saturation_ratio", 0.0)) >= float(config.saturation_sample_ratio)
    )
    high_freq_guard = (
        float(metrics.get("high_freq_error_ratio", 0.0)) >= float(config.high_freq_energy_threshold)
        and int(metrics.get("zero_crossings", 0)) >= max(1, int(config.oscillation_crossings) - 1)
    )

    if u_limited and str(problem) != "ROLLBACK":
        candidate[0] = min(candidate[0], current[0])
        candidate[1] = min(candidate[1], current[1])

    if high_freq_guard and str(problem) != "ROLLBACK":
        candidate[0] = min(candidate[0], current[0])
        candidate[1] = min(candidate[1], current[1])
        candidate[2] = max(candidate[2], current[2])

    kp_min = max(float(lower[0]), float(prior[0]) * float(config.kp_trust_min_scale))
    kp_max = min(float(upper[0]), float(prior[0]) * float(config.kp_trust_max_scale))
    candidate[0] = float(np.clip(candidate[0], kp_min, kp_max))

    kp_for_ratio = max(float(candidate[0]), 1e-6)
    prior_ki_ratio = float(prior[1]) / max(float(prior[0]), 1e-6)
    prior_kd_ratio = float(prior[2]) / max(float(prior[0]), 1e-6)

    ki_min = max(float(lower[1]), kp_for_ratio * prior_ki_ratio * float(config.ki_kp_ratio_min_scale))
    ki_max = min(float(upper[1]), kp_for_ratio * prior_ki_ratio * float(config.ki_kp_ratio_max_scale))
    kd_min = max(float(lower[2]), kp_for_ratio * prior_kd_ratio * float(config.kd_kp_ratio_min_scale))
    kd_max = min(float(upper[2]), kp_for_ratio * prior_kd_ratio * float(config.kd_kp_ratio_max_scale))
    before_ratio = candidate.copy()
    candidate[1] = float(np.clip(candidate[1], ki_min, ki_max))
    candidate[2] = float(np.clip(candidate[2], kd_min, kd_max))
    candidate = np.clip(candidate, lower, upper).astype(np.float32)
    projected_delta = (candidate - current).astype(np.float32)

    ratio_projection = bool(np.linalg.norm(candidate - before_ratio, ord=1) > 1e-9)
    return candidate, projected_delta, {
        "frequency_constraint_active": True,
        "actuator_guard_active": bool(u_limited),
        "high_freq_guard_active": bool(high_freq_guard),
        "ratio_projection_active": ratio_projection,
        "kp_trust_min": float(kp_min),
        "kp_trust_max": float(kp_max),
        "ki_kp_ratio_min": float(prior_ki_ratio * float(config.ki_kp_ratio_min_scale)),
        "ki_kp_ratio_max": float(prior_ki_ratio * float(config.ki_kp_ratio_max_scale)),
        "kd_kp_ratio_min": float(prior_kd_ratio * float(config.kd_kp_ratio_min_scale)),
        "kd_kp_ratio_max": float(prior_kd_ratio * float(config.kd_kp_ratio_max_scale)),
    }


def select_window_update(
    *,
    gains: np.ndarray,
    metrics: dict,
    history: list[dict],
    best_score: float,
    best_gains: np.ndarray,
    config: WindowPIDTunerConfig,
) -> tuple[np.ndarray, dict]:
    problem = classify_window(metrics, config)
    action, raw_delta = proposed_delta_for_problem(problem, gains, metrics, config)
    score = float(metrics["score"])
    rollback = False
    sustained_bias = is_sustained_bias(metrics, config)
    setpoint_transition = bool(metrics.get("setpoint_transition_active", False))
    operating_transition = bool(metrics.get("operating_transition_active", False))
    startup_guard = bool(metrics.get("startup_guard_active", False))
    fine_persistent_bias = (
        problem == "STEADY_STATE_ERROR"
        and float(metrics.get("same_sign_ratio", 0.0)) >= float(config.sustained_bias_same_sign_ratio)
        and int(metrics.get("zero_crossings", 0)) <= 1
    )
    allow_rollback = (not setpoint_transition) and (not operating_transition) and not (
        (bool(config.use_frequency_prior_constraints) and sustained_bias) or fine_persistent_bias
    )
    ki_setpoint_guard = False
    startup_guard_hold = False

    if (
        allow_rollback
        and len(history) >= int(config.min_history_for_rollback)
        and np.isfinite(best_score)
        and score > float(config.rollback_score_ratio) * float(best_score)
    ):
        problem = "ROLLBACK"
        action = "ROLLBACK"
        raw_delta = float(config.rollback_blend) * (np.asarray(best_gains, dtype=np.float32) - gains)
        rollback = True
    elif action != "DONE":
        failed_count = recent_failed_action_count(history, action)
        if failed_count == 1:
            raw_delta = 0.5 * raw_delta
            action = f"{action}_CAUTIOUS"
        elif failed_count >= 2:
            raw_delta = 0.25 * raw_delta
            action = f"{action}_VERY_CAUTIOUS"

    if (not rollback) and startup_guard:
        severe_startup_overshoot = float(metrics.get("overshoot_pct", 0.0)) >= float(config.startup_guard_overshoot_action_pct)
        if problem == "OVERSHOOTING" and not severe_startup_overshoot:
            raw_delta[:] = 0.0
            startup_guard_hold = True
            problem = "STARTUP_GUARD"
            action = "HOLD_STARTUP_TRANSIENT"
        blocked_kp = raw_delta[0] > 0.0
        blocked_ki = raw_delta[1] > 0.0
        if blocked_kp or blocked_ki:
            raw_delta[0] = min(float(raw_delta[0]), 0.0)
            raw_delta[1] = min(float(raw_delta[1]), 0.0)
            startup_guard_hold = True
            if np.linalg.norm(raw_delta, ord=1) <= 1e-9:
                problem = "STARTUP_GUARD"
                action = "HOLD_STARTUP_TRANSIENT"
            elif not action.endswith("_STARTUP_GUARD"):
                action = f"{action}_STARTUP_GUARD"

    if (not rollback) and bool(config.use_frequency_prior_constraints) and setpoint_transition and raw_delta[1] > 0.0:
        raw_delta[1] = float(config.setpoint_transition_ki_scale) * raw_delta[1]
        ki_setpoint_guard = True
        if action != "DONE" and not action.endswith("_SETPOINT_GUARD"):
            action = f"{action}_SETPOINT_GUARD"

    max_delta = np.asarray([config.max_delta_kp, config.max_delta_ki, config.max_delta_kd], dtype=np.float32)
    clipped_delta = np.clip(raw_delta, -max_delta, max_delta).astype(np.float32)
    smoothed_delta = float(config.update_smoothing) * clipped_delta
    lower, upper = gain_bounds(config)
    candidate_gains = np.clip(gains + smoothed_delta, lower, upper).astype(np.float32)
    new_gains, final_delta, constraint_info = apply_frequency_prior_constraints(
        gains=gains,
        candidate_gains=candidate_gains,
        smoothed_delta=smoothed_delta,
        problem=problem,
        metrics=metrics,
        config=config,
    )

    info = {
        "problem": problem,
        "action": action,
        "action_base": base_action_name(action),
        "raw_delta_kp": float(raw_delta[0]),
        "raw_delta_ki": float(raw_delta[1]),
        "raw_delta_kd": float(raw_delta[2]),
        "delta_kp": float(final_delta[0]),
        "delta_ki": float(final_delta[1]),
        "delta_kd": float(final_delta[2]),
        "rollback": bool(rollback),
        "sustained_bias": bool(sustained_bias),
        "startup_guard_active": bool(startup_guard),
        "startup_guard_hold_active": bool(startup_guard_hold),
        "setpoint_transition_active": bool(setpoint_transition),
        "operating_transition_active": bool(operating_transition),
        "ki_setpoint_guard_active": bool(ki_setpoint_guard),
        **constraint_info,
    }
    return new_gains, info


def rollout_fixed_pid(config: WindowPIDTunerConfig, gains: np.ndarray) -> dict:
    rng = np.random.default_rng(int(config.seed))
    n_steps = int(config.n_steps)
    plant = SecondOrderDelayPlant(build_plant_config(config))
    pid = PIDController(build_pid_config(config))
    current_y = plant.reset(y0=0.0, ydot0=0.0, u0=0.0)
    pid.reset()

    r = build_setpoint_profile(config, n_steps)
    load_disturbance = build_load_disturbance_profile(config, n_steps)
    measurement_noise_std = build_measurement_noise_std_profile(config, n_steps)
    change_step = plant_change_step(config, n_steps)
    t = np.arange(n_steps, dtype=np.float32) * float(config.dt)
    y = np.zeros(n_steps, dtype=np.float32)
    y_meas = np.zeros(n_steps, dtype=np.float32)
    u = np.zeros(n_steps, dtype=np.float32)
    e = np.zeros(n_steps, dtype=np.float32)
    kp = np.full(n_steps, float(gains[0]), dtype=np.float32)
    ki = np.full(n_steps, float(gains[1]), dtype=np.float32)
    kd = np.full(n_steps, float(gains[2]), dtype=np.float32)

    for k in range(n_steps):
        if change_step is not None and k == change_step:
            apply_plant_parameter_scales(plant, config=config)

        measurement = float(current_y + rng.normal(0.0, float(measurement_noise_std[k])))
        error = float(r[k]) - measurement
        current_u = pid.step(error=error, gains=tuple(float(x) for x in gains), output=measurement)
        current_y = plant.step(float(current_u + load_disturbance[k]))

        y[k] = float(current_y)
        y_meas[k] = float(measurement)
        u[k] = float(current_u)
        e[k] = float(r[k] - current_y)

    return finalize_rollout(
        t=t,
        r=r,
        y=y,
        y_meas=y_meas,
        u=u,
        e=e,
        kp=kp,
        ki=ki,
        kd=kd,
        gains=np.asarray(gains, dtype=np.float32),
        load_disturbance=load_disturbance,
    )


def run_window_pid_tuner(config: WindowPIDTunerConfig) -> tuple[dict, list[dict]]:
    rng = np.random.default_rng(int(config.seed))
    n_steps = int(config.n_steps)
    plant = SecondOrderDelayPlant(build_plant_config(config))
    pid = PIDController(build_pid_config(config))
    current_y = plant.reset(y0=0.0, ydot0=0.0, u0=0.0)
    pid.reset()

    gains = np.asarray([config.init_kp, config.init_ki, config.init_kd], dtype=np.float32)
    r = build_setpoint_profile(config, n_steps)
    load_disturbance = build_load_disturbance_profile(config, n_steps)
    measurement_noise_std = build_measurement_noise_std_profile(config, n_steps)
    change_step = plant_change_step(config, n_steps)
    setpoint_switch_step = setpoint_change_step(config, n_steps)
    operating_switch_steps = operating_condition_change_steps(config, n_steps)
    t = np.arange(n_steps, dtype=np.float32) * float(config.dt)

    y = np.zeros(n_steps, dtype=np.float32)
    y_meas = np.zeros(n_steps, dtype=np.float32)
    u = np.zeros(n_steps, dtype=np.float32)
    e = np.zeros(n_steps, dtype=np.float32)
    kp = np.zeros(n_steps, dtype=np.float32)
    ki = np.zeros(n_steps, dtype=np.float32)
    kd = np.zeros(n_steps, dtype=np.float32)
    update_flag = np.zeros(n_steps, dtype=np.float32)
    problem_code = np.zeros(n_steps, dtype=np.float32)

    window_steps = max(1, int(round(float(config.window_seconds) / float(config.dt))))
    min_window_steps = max(1, int(round(float(config.min_window_seconds) / float(config.dt))))
    update_steps = max(1, int(round(float(config.update_seconds) / float(config.dt))))
    next_update_step = min_window_steps

    history: list[dict] = []
    best_score = float("inf")
    best_gains = gains.copy()
    startup_guard_released = not bool(config.use_startup_guard)
    was_setpoint_transition_active = False
    was_operating_transition_active = False

    for k in range(n_steps):
        if change_step is not None and k == change_step:
            apply_plant_parameter_scales(plant, config=config)
        if setpoint_switch_step is not None and k == setpoint_switch_step:
            best_score = float("inf")
            best_gains = gains.copy()

        measurement = float(current_y + rng.normal(0.0, float(measurement_noise_std[k])))
        error = float(r[k]) - measurement
        current_u = pid.step(error=error, gains=tuple(float(x) for x in gains), output=measurement)
        current_y = plant.step(float(current_u + load_disturbance[k]))

        y[k] = float(current_y)
        y_meas[k] = float(measurement)
        u[k] = float(current_u)
        e[k] = float(r[k] - current_y)

        if k >= next_update_step and k >= min_window_steps:
            start = max(0, k + 1 - window_steps)
            metrics = compute_window_metrics(
                t=t[start : k + 1],
                r=r[start : k + 1],
                y=y[start : k + 1],
                u=u[start : k + 1],
                e=e[start : k + 1],
                config=config,
            )
            transition_active, transition_age = setpoint_transition_guard_active(
                step=k,
                switch_step=setpoint_switch_step,
                metrics=metrics,
                config=config,
            )
            operating_active, operating_age = operating_transition_guard_active(
                step=k,
                switch_steps=operating_switch_steps,
                config=config,
            )
            metrics["setpoint_transition_active"] = bool(transition_active)
            metrics["setpoint_transition_age"] = float(transition_age)
            metrics["operating_transition_active"] = bool(operating_active)
            metrics["operating_transition_age"] = float(operating_age)
            if (was_setpoint_transition_active and not transition_active) or (
                was_operating_transition_active and not operating_active
            ):
                best_score = float("inf")
                best_gains = gains.copy()
            was_setpoint_transition_active = bool(transition_active)
            was_operating_transition_active = bool(operating_active)
            release_ready = startup_guard_release_ready(metrics, config)
            max_age_reached = bool(
                float(config.startup_guard_max_seconds) >= 0.0
                and float(t[k]) >= float(config.startup_guard_max_seconds)
            )
            if (not startup_guard_released) and (release_ready or max_age_reached):
                startup_guard_released = True
            metrics["startup_guard_release_ready"] = bool(release_ready)
            metrics["startup_guard_max_age_reached"] = bool(max_age_reached)
            metrics["startup_guard_active"] = bool(config.use_startup_guard and not startup_guard_released)
            metrics["startup_guard_released"] = bool(startup_guard_released)
            close_previous_history_event(history, current_score=float(metrics["score"]), config=config)
            eligible_for_best = (
                not bool(metrics["setpoint_transition_active"])
                and not bool(metrics["operating_transition_active"])
                and not bool(metrics["startup_guard_active"])
            )
            metrics["eligible_for_best_score"] = bool(eligible_for_best)
            if eligible_for_best and float(metrics["score"]) < best_score:
                best_score = float(metrics["score"])
                best_gains = gains.copy()

            gains_before = gains.copy()
            new_gains, update_info = select_window_update(
                gains=gains,
                metrics=metrics,
                history=history,
                best_score=best_score,
                best_gains=best_gains,
                config=config,
            )
            gains = new_gains
            gain_delta_norm = float(np.linalg.norm(gains - gains_before, ord=1))
            update_flag[k] = 1.0 if gain_delta_norm > 1e-9 else 0.0
            problem_code[k] = float(PROBLEM_TO_CODE.get(str(update_info["problem"]), -1))

            event = {
                "step": int(k),
                "time": float(t[k]),
                "window_start_time": float(t[start]),
                "gains_before": [float(x) for x in gains_before],
                "gains_after": [float(x) for x in gains],
                "score_before": float(metrics["score"]),
                "best_score_before": float(best_score),
                **{key: float(value) if isinstance(value, (float, np.floating)) else int(value) for key, value in metrics.items()},
                **update_info,
            }
            history.append(event)
            next_update_step = k + update_steps

        kp[k] = float(gains[0])
        ki[k] = float(gains[1])
        kd[k] = float(gains[2])

    close_previous_history_event(history, current_score=float(np.mean(np.abs(e[-window_steps:]))), config=config)
    rollout = finalize_rollout(
        t=t,
        r=r,
        y=y,
        y_meas=y_meas,
        u=u,
        e=e,
        kp=kp,
        ki=ki,
        kd=kd,
        gains=gains,
        load_disturbance=load_disturbance,
        update_flag=update_flag,
        problem_code=problem_code,
    )
    rollout["window_seconds"] = float(config.window_seconds)
    rollout["update_seconds"] = float(config.update_seconds)
    rollout["num_gain_updates"] = int(np.sum(update_flag))
    return rollout, history


def write_event_csv(history: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "step",
        "time",
        "window_start_time",
        "problem",
        "action",
        "avg_error",
        "max_error",
        "overshoot_pct",
        "steady_state_error",
        "zero_crossings",
        "mean_abs_u_ratio",
        "saturation_ratio",
        "high_freq_error_ratio",
        "same_sign_ratio",
        "setpoint_delta_abs",
        "setpoint_delta_ratio",
        "setpoint_changed_in_window",
        "setpoint_transition_active",
        "setpoint_transition_age",
        "operating_transition_active",
        "operating_transition_age",
        "score_before",
        "score_after",
        "improved",
        "worse",
        "sustained_bias",
        "startup_guard_active",
        "startup_guard_released",
        "startup_guard_release_ready",
        "startup_guard_max_age_reached",
        "startup_guard_hold_active",
        "eligible_for_best_score",
        "ki_setpoint_guard_active",
        "frequency_constraint_active",
        "actuator_guard_active",
        "high_freq_guard_active",
        "ratio_projection_active",
        "delta_kp",
        "delta_ki",
        "delta_kd",
        "gains_before",
        "gains_after",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in history:
            row = {}
            for key in fieldnames:
                value = item.get(key, "")
                if key in {"gains_before", "gains_after"} and value != "":
                    value = json.dumps(value)
                row[key] = value
            writer.writerow(row)


def save_plot(*, fixed_rollout: dict, tuned_rollout: dict, history: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(15, 11))

    axes[0, 0].plot(fixed_rollout["t"], fixed_rollout["r"], "k--", linewidth=1.3, label="setpoint")
    axes[0, 0].plot(fixed_rollout["t"], fixed_rollout["y"], color="#2ca02c", linewidth=1.4, label="fixed frequency prior")
    axes[0, 0].plot(tuned_rollout["t"], tuned_rollout["y"], color="#1f77b4", linewidth=1.5, label="window tuned PID")
    axes[0, 0].set_title("Closed-Loop Output")
    axes[0, 0].set_ylabel("y")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    axes[0, 1].plot(fixed_rollout["t"], fixed_rollout["e"], color="#2ca02c", linewidth=1.2, label="fixed frequency prior")
    axes[0, 1].plot(tuned_rollout["t"], tuned_rollout["e"], color="#1f77b4", linewidth=1.3, label="window tuned PID")
    axes[0, 1].set_title("Tracking Error")
    axes[0, 1].set_ylabel("r - y")
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    axes[1, 0].plot(fixed_rollout["t"], fixed_rollout["u"], color="#2ca02c", linewidth=1.1, label="fixed frequency prior")
    axes[1, 0].plot(tuned_rollout["t"], tuned_rollout["u"], color="#1f77b4", linewidth=1.2, label="window tuned PID")
    if np.any(np.abs(tuned_rollout["load_disturbance"]) > 0.0):
        axes[1, 0].plot(
            tuned_rollout["t"],
            tuned_rollout["load_disturbance"],
            color="#d62728",
            linewidth=1.0,
            alpha=0.7,
            label="load disturbance",
        )
    axes[1, 0].set_title("Control Input")
    axes[1, 0].set_ylabel("u")
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    axes[1, 1].plot(tuned_rollout["t"], tuned_rollout["kp"], linewidth=1.4, label="Kp")
    axes[1, 1].plot(tuned_rollout["t"], tuned_rollout["ki"], linewidth=1.4, label="Ki")
    axes[1, 1].plot(tuned_rollout["t"], tuned_rollout["kd"], linewidth=1.4, label="Kd")
    axes[1, 1].set_title("Window-Tuned PID Gains")
    axes[1, 1].set_ylabel("gain")
    axes[1, 1].grid(True)
    axes[1, 1].legend()

    event_t = np.asarray([float(item["time"]) for item in history], dtype=float)
    avg_error = np.asarray([float(item["avg_error"]) for item in history], dtype=float)
    steady_error = np.asarray([float(item["steady_state_error"]) for item in history], dtype=float)
    overshoot_pct = np.asarray([float(item["overshoot_pct"]) for item in history], dtype=float)
    if len(history):
        axes[2, 0].plot(event_t, avg_error, marker="o", linewidth=1.2, label="avg abs error")
        axes[2, 0].plot(event_t, steady_error, marker="s", linewidth=1.2, label="steady error")
        axes[2, 0].plot(event_t, overshoot_pct / 10.0, marker="^", linewidth=1.1, label="overshoot % / 10")
    axes[2, 0].set_title("Rolling Window Metrics At Update Times")
    axes[2, 0].set_xlabel("Time [s]")
    axes[2, 0].grid(True)
    axes[2, 0].legend()

    axes[2, 1].plot(tuned_rollout["t"], tuned_rollout["problem_code"], linewidth=1.0, label="problem code")
    axes[2, 1].plot(tuned_rollout["t"], tuned_rollout["update_flag"], linewidth=1.0, label="update flag")
    axes[2, 1].set_yticks(list(PROBLEM_TO_CODE.values()))
    axes[2, 1].set_yticklabels(list(PROBLEM_TO_CODE.keys()))
    axes[2, 1].set_title("Window Diagnosis And Updates")
    axes[2, 1].set_xlabel("Time [s]")
    axes[2, 1].grid(True)
    axes[2, 1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def write_summary(
    *,
    config: WindowPIDTunerConfig,
    fixed_rollout: dict,
    tuned_rollout: dict,
    history: list[dict],
    out_path: Path,
) -> None:
    summary = {
        "config": asdict(config),
        "initial_frequency_prior_gains": [float(config.init_kp), float(config.init_ki), float(config.init_kd)],
        "final_window_tuned_gains": [float(x) for x in np.asarray(tuned_rollout["gains"], dtype=float)],
        "fixed_frequency_prior_metrics": metrics_summary(fixed_rollout),
        "window_tuned_metrics": metrics_summary(tuned_rollout),
        "num_gain_updates": int(tuned_rollout["num_gain_updates"]),
        "num_window_decisions": int(len(history)),
        "last_tuning_event": history[-1] if history else None,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = build_config(args)
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    init_gains = np.asarray([config.init_kp, config.init_ki, config.init_kd], dtype=np.float32)
    fixed_rollout = rollout_fixed_pid(config, init_gains)
    tuned_rollout, history = run_window_pid_tuner(config)

    plot_path = out_dir / "window_pid_tuner.png"
    summary_path = out_dir / "window_pid_tuner_summary.json"
    events_path = out_dir / "window_pid_tuning_events.csv"
    save_plot(fixed_rollout=fixed_rollout, tuned_rollout=tuned_rollout, history=history, out_path=plot_path)
    write_event_csv(history, events_path)
    write_summary(config=config, fixed_rollout=fixed_rollout, tuned_rollout=tuned_rollout, history=history, out_path=summary_path)

    print(f"Saved plot: {plot_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved events: {events_path}")
    print(f"Window seconds: {config.window_seconds:.3f}")
    print(f"Update seconds: {config.update_seconds:.3f}")
    print(f"Initial frequency-prior gains: {[float(x) for x in init_gains]}")
    print(f"Final window-tuned gains: {[float(x) for x in tuned_rollout['gains']]}")
    print(f"Number of window decisions: {len(history)}")
    print(f"Number of applied gain updates: {int(tuned_rollout['num_gain_updates'])}")
    print("Fixed frequency-prior metrics:")
    for key, value in metrics_summary(fixed_rollout).items():
        print(f"  {key}: {value:.6f}")
    print("Window tuned metrics:")
    for key, value in metrics_summary(tuned_rollout).items():
        print(f"  {key}: {value:.6f}")


if __name__ == "__main__":
    main()
