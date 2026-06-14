from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from flexible_joint_env.controller import LoadAnglePIDConfig, LoadAnglePIDController, PIDGains
from flexible_joint_env.dynamics import FlexibleJointDynamicsConfig, FlexibleJointPlant
from run_flexible_joint_siso_pid import build_reference_profile, compute_phase_metrics, FlexibleJointSISOConfig


PROBLEM_TO_CODE = {
    "GOOD": 0,
    "SLOW_RESPONSE": 1,
    "STEADY_STATE_ERROR": 2,
    "OVERSHOOTING": 3,
    "OSCILLATING": 4,
    "FLEX_OSCILLATION": 5,
    "STARTUP_GUARD": 6,
}


@dataclass
class FlexibleJointWindowTunerConfig:
    dt: float = 0.001
    horizon_seconds: float = 30.0
    seed: int = 0

    reference_profile: str = "sine"
    reference_final: float = 0.05
    reference_start_time: float = 0.5
    reference_rise_time: float = 3.0
    sine_amplitude: float = 0.2
    sine_omega: float = 0.5
    sine_amplitude_after: float | None = None
    sine_omega_after: float | None = 1.0
    regime_change_time: float | None = 15.0
    regime_change_fraction: float = 0.5

    init_kp: float = 0.21127480268478394
    init_ki: float = 0.040792759507894516
    init_kd: float = 0.017436718568205833
    baseline_kp: float = 0.12
    baseline_ki: float = 0.0
    baseline_kd: float = 0.005

    kp_min: float = 0.0
    kp_max: float = 1.2
    ki_min: float = 0.0
    ki_max: float = 0.25
    kd_min: float = 0.0
    kd_max: float = 0.08
    u_min: float = -2.0
    u_max: float = 2.0
    integral_limit: float = 0.5

    I_scale: float = 1.0
    J_scale: float = 1.0
    k_scale: float = 1.0
    k_scale_after: float | None = 0.7
    m0gl_scale: float = 1.0
    disturbance_type: str = "sine"
    disturbance_location: str = "load"
    disturbance_amplitude: float = 0.002
    disturbance_frequency: float = 0.35
    disturbance_start_time: float = 0.0
    process_noise_std: float = 0.0
    measurement_noise_std: float = 0.0005

    window_seconds: float = 10.0
    update_seconds: float = 5.0
    min_update_time_seconds: float = 8.0
    startup_guard_seconds: float = 8.0

    max_delta_kp: float = 0.035
    max_delta_ki: float = 0.010
    max_delta_kd: float = 0.004
    smoothing: float = 0.70

    good_error_ratio: float = 0.08
    slow_error_ratio: float = 0.22
    steady_error_ratio: float = 0.12
    oscillation_crossings: int = 4
    high_freq_error_threshold: float = 0.30

    use_flex_frequency_guard: bool = True
    flex_abs_threshold: float = 0.030
    flex_rms_threshold: float = 0.012
    flex_high_freq_threshold: float = 0.35
    flex_energy_weight: float = 4.0

    out_dir: str = "artifacts/flexible_joint_window_pid_tuner"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rolling-window PID tuner for the flexible-joint SISO model with optional flex-frequency guard."
    )
    parser.add_argument("--out-dir", type=str, default=FlexibleJointWindowTunerConfig.out_dir)
    parser.add_argument("--dt", type=float, default=FlexibleJointWindowTunerConfig.dt)
    parser.add_argument("--horizon-seconds", type=float, default=FlexibleJointWindowTunerConfig.horizon_seconds)
    parser.add_argument("--seed", type=int, default=FlexibleJointWindowTunerConfig.seed)
    parser.add_argument("--sine-amplitude", type=float, default=FlexibleJointWindowTunerConfig.sine_amplitude)
    parser.add_argument("--sine-omega", type=float, default=FlexibleJointWindowTunerConfig.sine_omega)
    parser.add_argument("--sine-amplitude-after", type=float, default=None)
    parser.add_argument("--sine-omega-after", type=float, default=FlexibleJointWindowTunerConfig.sine_omega_after)
    parser.add_argument("--regime-change-time", type=float, default=FlexibleJointWindowTunerConfig.regime_change_time)
    parser.add_argument("--init-kp", type=float, default=FlexibleJointWindowTunerConfig.init_kp)
    parser.add_argument("--init-ki", type=float, default=FlexibleJointWindowTunerConfig.init_ki)
    parser.add_argument("--init-kd", type=float, default=FlexibleJointWindowTunerConfig.init_kd)
    parser.add_argument("--baseline-kp", type=float, default=FlexibleJointWindowTunerConfig.baseline_kp)
    parser.add_argument("--baseline-ki", type=float, default=FlexibleJointWindowTunerConfig.baseline_ki)
    parser.add_argument("--baseline-kd", type=float, default=FlexibleJointWindowTunerConfig.baseline_kd)
    parser.add_argument("--kp-max", type=float, default=FlexibleJointWindowTunerConfig.kp_max)
    parser.add_argument("--ki-max", type=float, default=FlexibleJointWindowTunerConfig.ki_max)
    parser.add_argument("--kd-max", type=float, default=FlexibleJointWindowTunerConfig.kd_max)
    parser.add_argument("--k-scale-after", type=float, default=FlexibleJointWindowTunerConfig.k_scale_after)
    parser.add_argument("--disturbance-amplitude", type=float, default=FlexibleJointWindowTunerConfig.disturbance_amplitude)
    parser.add_argument("--disturbance-frequency", type=float, default=FlexibleJointWindowTunerConfig.disturbance_frequency)
    parser.add_argument("--measurement-noise-std", type=float, default=FlexibleJointWindowTunerConfig.measurement_noise_std)
    parser.add_argument("--window-seconds", type=float, default=FlexibleJointWindowTunerConfig.window_seconds)
    parser.add_argument("--update-seconds", type=float, default=FlexibleJointWindowTunerConfig.update_seconds)
    parser.add_argument("--no-flex-frequency-guard", action="store_true")
    parser.add_argument("--flex-abs-threshold", type=float, default=FlexibleJointWindowTunerConfig.flex_abs_threshold)
    parser.add_argument("--flex-rms-threshold", type=float, default=FlexibleJointWindowTunerConfig.flex_rms_threshold)
    parser.add_argument("--flex-high-freq-threshold", type=float, default=FlexibleJointWindowTunerConfig.flex_high_freq_threshold)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> FlexibleJointWindowTunerConfig:
    return FlexibleJointWindowTunerConfig(
        dt=float(args.dt),
        horizon_seconds=float(args.horizon_seconds),
        seed=int(args.seed),
        sine_amplitude=float(args.sine_amplitude),
        sine_omega=float(args.sine_omega),
        sine_amplitude_after=None if args.sine_amplitude_after is None else float(args.sine_amplitude_after),
        sine_omega_after=None if args.sine_omega_after is None else float(args.sine_omega_after),
        regime_change_time=None if args.regime_change_time is None else float(args.regime_change_time),
        init_kp=float(args.init_kp),
        init_ki=float(args.init_ki),
        init_kd=float(args.init_kd),
        baseline_kp=float(args.baseline_kp),
        baseline_ki=float(args.baseline_ki),
        baseline_kd=float(args.baseline_kd),
        kp_max=float(args.kp_max),
        ki_max=float(args.ki_max),
        kd_max=float(args.kd_max),
        k_scale_after=None if args.k_scale_after is None else float(args.k_scale_after),
        disturbance_amplitude=float(args.disturbance_amplitude),
        disturbance_frequency=float(args.disturbance_frequency),
        measurement_noise_std=float(args.measurement_noise_std),
        window_seconds=float(args.window_seconds),
        update_seconds=float(args.update_seconds),
        use_flex_frequency_guard=not bool(args.no_flex_frequency_guard),
        flex_abs_threshold=float(args.flex_abs_threshold),
        flex_rms_threshold=float(args.flex_rms_threshold),
        flex_high_freq_threshold=float(args.flex_high_freq_threshold),
        out_dir=str(args.out_dir),
    )


def make_reference_config(config: FlexibleJointWindowTunerConfig) -> FlexibleJointSISOConfig:
    return FlexibleJointSISOConfig(
        dt=config.dt,
        horizon_seconds=config.horizon_seconds,
        seed=config.seed,
        reference_profile=config.reference_profile,
        reference_final=config.reference_final,
        reference_start_time=config.reference_start_time,
        reference_rise_time=config.reference_rise_time,
        sine_amplitude=config.sine_amplitude,
        sine_omega=config.sine_omega,
        sine_amplitude_after=config.sine_amplitude_after,
        sine_omega_after=config.sine_omega_after,
        regime_change_time=config.regime_change_time,
        regime_change_fraction=config.regime_change_fraction,
    )


def run_rollout(config: FlexibleJointWindowTunerConfig, *, mode: str, gains0: np.ndarray) -> dict:
    rng = np.random.default_rng(config.seed)
    plant = FlexibleJointPlant(
        FlexibleJointDynamicsConfig(
            dt=config.dt,
            I_scale=config.I_scale,
            J_scale=config.J_scale,
            k_scale=config.k_scale,
            m0gl_scale=config.m0gl_scale,
            disturbance_type=config.disturbance_type,
            disturbance_location=config.disturbance_location,
            disturbance_amplitude=config.disturbance_amplitude,
            disturbance_frequency=config.disturbance_frequency,
            disturbance_start_time=config.disturbance_start_time,
            process_noise_std=config.process_noise_std,
        )
    )
    controller = LoadAnglePIDController(
        LoadAnglePIDConfig(
            dt=config.dt,
            u_min=config.u_min,
            u_max=config.u_max,
            integral_limit=config.integral_limit,
        )
    )

    n_steps = int(round(config.horizon_seconds / config.dt))
    t = np.arange(n_steps, dtype=float) * config.dt
    reference = build_reference_profile(make_reference_config(config), t)
    change_time = config.regime_change_time
    state = plant.reset(np.zeros(4, dtype=float), seed=config.seed)
    controller.reset()

    state_hist = np.zeros((n_steps, 4), dtype=float)
    theta_l_meas = np.zeros(n_steps, dtype=float)
    theta_l_dot_meas = np.zeros(n_steps, dtype=float)
    error_hist = np.zeros(n_steps, dtype=float)
    u_hist = np.zeros(n_steps, dtype=float)
    u_pid_hist = np.zeros(n_steps, dtype=float)
    u_ff_hist = np.zeros(n_steps, dtype=float)
    disturbance_hist = np.zeros(n_steps, dtype=float)
    kp_hist = np.zeros(n_steps, dtype=float)
    ki_hist = np.zeros(n_steps, dtype=float)
    kd_hist = np.zeros(n_steps, dtype=float)
    update_flag = np.zeros(n_steps, dtype=float)
    problem_code = np.zeros(n_steps, dtype=float)
    flex_guard_flag = np.zeros(n_steps, dtype=float)
    saturated = np.zeros(n_steps, dtype=bool)

    gains = np.asarray(gains0, dtype=float).copy()
    history: list[dict] = []
    plant_changed = False
    next_update = max(float(config.min_update_time_seconds), float(config.window_seconds))
    update_period = max(float(config.update_seconds), float(config.dt))

    for idx, current_t in enumerate(t):
        if (
            config.k_scale_after is not None
            and change_time is not None
            and (not plant_changed)
            and current_t >= float(change_time)
        ):
            plant.config.k_scale = float(config.k_scale_after)
            plant._set_effective_params()
            plant_changed = True

        measured_theta = float(state[0] + rng.normal(0.0, config.measurement_noise_std))
        measured_theta_dot = float(state[1])

        if mode in ("window", "flex_window") and current_t + 1e-12 >= next_update:
            start_t = current_t - float(config.window_seconds)
            start_idx = int(max(0, np.searchsorted(t, start_t)))
            metrics = compute_window_metrics(
                t=t[start_idx:idx],
                reference=reference[start_idx:idx],
                theta_l=state_hist[start_idx:idx, 0],
                theta_m=state_hist[start_idx:idx, 2],
                error=error_hist[start_idx:idx],
                control=u_hist[start_idx:idx],
                config=config,
            )
            new_gains, info = select_update(
                gains=gains,
                metrics=metrics,
                config=config,
                use_flex_guard=(mode == "flex_window"),
                current_t=current_t,
            )
            gains = new_gains
            history.append({**info, **metrics, "time": float(current_t), "gains": gains.tolist()})
            update_flag[idx] = 1.0
            problem_code[idx] = PROBLEM_TO_CODE.get(str(info["problem"]), 0)
            flex_guard_flag[idx] = 1.0 if bool(info.get("flex_guard_active", False)) else 0.0
            next_update += update_period

        u, aux = controller.step(
            reference=float(reference[idx]),
            measured_theta_l=measured_theta,
            measured_theta_l_dot=measured_theta_dot,
            gains=PIDGains(kp=float(gains[0]), ki=float(gains[1]), kd=float(gains[2])),
        )
        next_state = plant.step(u)

        state_hist[idx] = next_state
        theta_l_meas[idx] = measured_theta
        theta_l_dot_meas[idx] = measured_theta_dot
        error_hist[idx] = float(reference[idx] - next_state[0])
        u_hist[idx] = u
        u_pid_hist[idx] = aux["u_pid"]
        u_ff_hist[idx] = aux["u_ff"]
        disturbance_hist[idx] = plant.disturbance(float(current_t))
        saturated[idx] = bool(aux["saturated"])
        kp_hist[idx], ki_hist[idx], kd_hist[idx] = gains
        state = next_state

    rollout = {
        "mode": mode,
        "t": t,
        "reference": reference,
        "state": state_hist,
        "theta_l": state_hist[:, 0],
        "theta_l_dot": state_hist[:, 1],
        "theta_m": state_hist[:, 2],
        "theta_m_dot": state_hist[:, 3],
        "flex_deflection": state_hist[:, 0] - state_hist[:, 2],
        "theta_l_measured": theta_l_meas,
        "theta_l_dot_measured": theta_l_dot_meas,
        "error": error_hist,
        "u": u_hist,
        "u_pid": u_pid_hist,
        "u_ff": u_ff_hist,
        "disturbance": disturbance_hist,
        "kp": kp_hist,
        "ki": ki_hist,
        "kd": kd_hist,
        "update_flag": update_flag,
        "problem_code": problem_code,
        "flex_guard_flag": flex_guard_flag,
        "saturated": saturated,
        "history": history,
    }
    rollout["metrics"] = compute_rollout_metrics(rollout, config)
    rollout["phase_metrics"] = compute_phase_metrics(
        t=t,
        reference=reference,
        state_hist=state_hist,
        error=error_hist,
        control=u_hist,
        saturated=saturated,
        change_time=change_time,
    )
    return rollout


def compute_window_metrics(
    *,
    t: np.ndarray,
    reference: np.ndarray,
    theta_l: np.ndarray,
    theta_m: np.ndarray,
    error: np.ndarray,
    control: np.ndarray,
    config: FlexibleJointWindowTunerConfig,
) -> dict:
    if len(error) < 8:
        return {
            "avg_error": 0.0,
            "steady_error": 0.0,
            "zero_crossings": 0,
            "high_freq_error_ratio": 0.0,
            "max_abs_flex": 0.0,
            "flex_rms": 0.0,
            "flex_high_freq_ratio": 0.0,
            "score": 0.0,
        }
    scale = max(float(np.max(np.abs(reference))), float(config.sine_amplitude), 1e-6)
    tail_start = int(0.8 * len(error))
    flex = np.asarray(theta_l - theta_m, dtype=float)
    avg_error = float(np.mean(np.abs(error)))
    steady_error = float(np.mean(np.abs(error[tail_start:])))
    max_abs_flex = float(np.max(np.abs(flex)))
    flex_rms = float(np.sqrt(np.mean(flex**2)))
    high_freq_error_ratio = compute_high_freq_energy_ratio(error)
    flex_high_freq_ratio = compute_high_freq_energy_ratio(flex)
    zero_crossings = count_zero_crossings(error, deadband=0.02 * scale)
    score = float(
        avg_error
        + 0.7 * steady_error
        + config.flex_energy_weight * flex_rms
        + 0.2 * max_abs_flex
    )
    return {
        "avg_error": avg_error,
        "steady_error": steady_error,
        "avg_error_ratio": float(avg_error / scale),
        "steady_error_ratio": float(steady_error / scale),
        "zero_crossings": int(zero_crossings),
        "high_freq_error_ratio": high_freq_error_ratio,
        "max_abs_flex": max_abs_flex,
        "flex_rms": flex_rms,
        "flex_high_freq_ratio": flex_high_freq_ratio,
        "mean_abs_u": float(np.mean(np.abs(control))) if len(control) else 0.0,
        "score": score,
    }


def select_update(
    *,
    gains: np.ndarray,
    metrics: dict,
    config: FlexibleJointWindowTunerConfig,
    use_flex_guard: bool,
    current_t: float,
) -> tuple[np.ndarray, dict]:
    problem = classify_window(metrics, config, use_flex_guard=use_flex_guard)
    flex_guard = problem == "FLEX_OSCILLATION"
    delta = np.zeros(3, dtype=float)

    if current_t <= float(config.startup_guard_seconds):
        problem = "STARTUP_GUARD"
    elif problem == "FLEX_OSCILLATION":
        delta = np.array([0.0, -config.max_delta_ki, 0.25 * config.max_delta_kd], dtype=float)
    elif problem == "OSCILLATING":
        delta = np.array([-0.7 * config.max_delta_kp, -0.7 * config.max_delta_ki, 0.5 * config.max_delta_kd], dtype=float)
    elif problem == "STEADY_STATE_ERROR":
        delta = np.array([0.0, config.max_delta_ki, 0.0], dtype=float)
    elif problem == "SLOW_RESPONSE":
        delta = np.array([config.max_delta_kp, 0.25 * config.max_delta_ki, 0.0], dtype=float)

    if use_flex_guard and is_flex_activity_high(metrics, config) and problem != "FLEX_OSCILLATION":
        delta[0] = min(delta[0], 0.25 * config.max_delta_kp)
        delta[1] = min(delta[1], 0.0)
        delta[2] = max(delta[2], 0.15 * config.max_delta_kd)
        flex_guard = True

    smoothed = float(config.smoothing) * delta
    lower = np.asarray([config.kp_min, config.ki_min, config.kd_min], dtype=float)
    upper = np.asarray([config.kp_max, config.ki_max, config.kd_max], dtype=float)
    new_gains = np.clip(np.asarray(gains, dtype=float) + smoothed, lower, upper)
    return new_gains, {
        "problem": problem,
        "delta_kp": float(new_gains[0] - gains[0]),
        "delta_ki": float(new_gains[1] - gains[1]),
        "delta_kd": float(new_gains[2] - gains[2]),
        "flex_guard_active": bool(flex_guard),
    }


def classify_window(metrics: dict, config: FlexibleJointWindowTunerConfig, *, use_flex_guard: bool) -> str:
    if use_flex_guard and is_flex_activity_high(metrics, config):
        return "FLEX_OSCILLATION"
    if (
        int(metrics.get("zero_crossings", 0)) >= int(config.oscillation_crossings)
        and float(metrics.get("high_freq_error_ratio", 0.0)) >= float(config.high_freq_error_threshold)
    ):
        return "OSCILLATING"
    if float(metrics.get("steady_error_ratio", 0.0)) >= float(config.steady_error_ratio):
        return "STEADY_STATE_ERROR"
    if float(metrics.get("avg_error_ratio", 0.0)) >= float(config.slow_error_ratio):
        return "SLOW_RESPONSE"
    if float(metrics.get("avg_error_ratio", 0.0)) <= float(config.good_error_ratio):
        return "GOOD"
    return "SLOW_RESPONSE"


def is_flex_activity_high(metrics: dict, config: FlexibleJointWindowTunerConfig) -> bool:
    return bool(
        float(metrics.get("max_abs_flex", 0.0)) >= float(config.flex_abs_threshold)
        or float(metrics.get("flex_rms", 0.0)) >= float(config.flex_rms_threshold)
        or float(metrics.get("flex_high_freq_ratio", 0.0)) >= float(config.flex_high_freq_threshold)
    )


def count_zero_crossings(signal: np.ndarray, deadband: float) -> int:
    x = np.asarray(signal, dtype=float)
    signs = np.sign(x)
    signs[np.abs(x) <= float(deadband)] = 0.0
    nonzero = signs[signs != 0.0]
    if len(nonzero) < 2:
        return 0
    return int(np.sum(nonzero[:-1] * nonzero[1:] < 0.0))


def compute_high_freq_energy_ratio(signal: np.ndarray) -> float:
    x = np.asarray(signal, dtype=float)
    if len(x) < 8:
        return 0.0
    x = x - float(np.mean(x))
    spectrum = np.fft.rfft(x * np.hanning(len(x)))
    power = np.abs(spectrum) ** 2
    if len(power) <= 3:
        return 0.0
    power[0] = 0.0
    total = float(np.sum(power))
    if total <= 1e-12:
        return 0.0
    split = max(1, int(np.floor(0.35 * len(power))))
    return float(np.clip(np.sum(power[split:]) / total, 0.0, 1.0))


def compute_rollout_metrics(rollout: dict, config: FlexibleJointWindowTunerConfig) -> dict:
    t = rollout["t"]
    dt = float(t[1] - t[0]) if len(t) > 1 else float(config.dt)
    error = np.asarray(rollout["error"], dtype=float)
    flex = np.asarray(rollout["flex_deflection"], dtype=float)
    u = np.asarray(rollout["u"], dtype=float)
    return {
        "iae": float(np.sum(np.abs(error)) * dt),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "steady_abs_error": float(np.mean(np.abs(error[int(0.8 * len(error)) :]))),
        "steady_rmse": float(np.sqrt(np.mean(error[int(0.8 * len(error)) :] ** 2))),
        "max_abs_error": float(np.max(np.abs(error))),
        "max_abs_flex_deflection": float(np.max(np.abs(flex))),
        "flex_rms": float(np.sqrt(np.mean(flex**2))),
        "max_abs_control": float(np.max(np.abs(u))),
        "saturation_fraction": float(np.mean(np.abs(u) >= 0.98 * max(abs(config.u_min), abs(config.u_max)))),
        "final_kp": float(rollout["kp"][-1]),
        "final_ki": float(rollout["ki"][-1]),
        "final_kd": float(rollout["kd"][-1]),
    }


def save_plot(rollouts: dict[str, dict], config: FlexibleJointWindowTunerConfig, out_path: Path) -> None:
    colors = {
        "fixed_prior": "#0072B2",
        "window": "#D55E00",
        "flex_window": "#CC79A7",
        "baseline": "#000000",
    }
    labels = {
        "fixed_prior": "fixed frequency prior",
        "window": "window tuner",
        "flex_window": "flex-frequency window tuner",
        "baseline": "low-bandwidth baseline",
    }
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    fig.suptitle("Flexible-Joint Window PID Tuning with Flex-Frequency Metric", fontsize=14)

    first = next(iter(rollouts.values()))
    axes[0].plot(first["t"], first["reference"], color="#000000", linestyle="--", linewidth=1.8, label="reference")
    for key, rollout in rollouts.items():
        axes[0].plot(rollout["t"], rollout["theta_l"], color=colors[key], linewidth=1.4, label=labels[key])
    axes[0].set_ylabel("theta_l (rad)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    for key, rollout in rollouts.items():
        axes[1].plot(rollout["t"], rollout["error"], color=colors[key], linewidth=1.2, label=labels[key])
    axes[1].axhline(0.0, color="#000000", linewidth=0.8)
    axes[1].set_ylabel("error")
    axes[1].grid(True, alpha=0.3)

    for key, rollout in rollouts.items():
        axes[2].plot(rollout["t"], rollout["flex_deflection"], color=colors[key], linewidth=1.2, label=labels[key])
    axes[2].axhline(0.0, color="#000000", linewidth=0.8)
    axes[2].set_ylabel("theta_l-theta_m")
    axes[2].grid(True, alpha=0.3)

    for key in ("window", "flex_window"):
        rollout = rollouts[key]
        axes[3].plot(rollout["t"], rollout["kp"], color=colors[key], linewidth=1.2, label=f"Kp {labels[key]}")
        axes[3].plot(rollout["t"], rollout["ki"], color=colors[key], linestyle="--", linewidth=1.2, label=f"Ki {labels[key]}")
        axes[3].plot(rollout["t"], rollout["kd"], color=colors[key], linestyle=":", linewidth=1.2, label=f"Kd {labels[key]}")
        update_times = rollout["t"][rollout["update_flag"] > 0.0]
        for update_t in update_times:
            axes[3].axvline(float(update_t), color=colors[key], linewidth=0.7, alpha=0.25)
    axes[3].set_xlabel("time (s)")
    axes[3].set_ylabel("gains")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="best", ncol=2, fontsize=8)

    if config.regime_change_time is not None:
        for ax in axes:
            ax.axvline(float(config.regime_change_time), color="#000000", linestyle=":", linewidth=1.0, alpha=0.7)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    config = build_config(parse_args())
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prior_gains = np.asarray([config.init_kp, config.init_ki, config.init_kd], dtype=float)
    baseline_gains = np.asarray([config.baseline_kp, config.baseline_ki, config.baseline_kd], dtype=float)
    rollouts = {
        "baseline": run_rollout(config, mode="fixed", gains0=baseline_gains),
        "fixed_prior": run_rollout(config, mode="fixed", gains0=prior_gains),
        "window": run_rollout(config, mode="window", gains0=prior_gains),
        "flex_window": run_rollout(config, mode="flex_window", gains0=prior_gains),
    }

    plot_path = out_dir / "flexible_joint_window_pid_tuner.png"
    save_plot(rollouts, config, plot_path)

    summary = {
        "method": "rolling-window PID tuning with optional flex-frequency guard",
        "config": asdict(config),
        "metrics": {key: rollout["metrics"] for key, rollout in rollouts.items()},
        "phase_metrics": {key: rollout["phase_metrics"] for key, rollout in rollouts.items()},
        "histories": {
            key: rollout["history"]
            for key, rollout in rollouts.items()
            if key in ("window", "flex_window")
        },
        "plot_path": str(plot_path),
    }
    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Flexible Joint Window PID Tuner ===")
    for key, rollout in rollouts.items():
        m = rollout["metrics"]
        print(
            f"{key}: rmse={m['rmse']:.6f}, iae={m['iae']:.6f}, "
            f"max_flex={m['max_abs_flex_deflection']:.6f}, "
            f"final_gains=({m['final_kp']:.4f}, {m['final_ki']:.4f}, {m['final_kd']:.4f})"
        )
    print(f"Saved plot: {plot_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
