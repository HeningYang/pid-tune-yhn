from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from flexible_joint_env.controller import (
    LoadAngleGravityPIDController,
    LoadAnglePIDConfig,
    LoadAnglePIDController,
    PIDGains,
)
from flexible_joint_env.dynamics import FlexibleJointDynamicsConfig, FlexibleJointPlant


@dataclass
class FlexibleJointSISOConfig:
    dt: float = 0.001
    horizon_seconds: float = 10.0
    seed: int = 0

    reference_initial: float = 0.0
    reference_final: float = 0.05
    reference_profile: str = "step"
    reference_start_time: float = 0.5
    reference_rise_time: float = 3.0
    sine_amplitude: float = 0.2
    sine_omega: float = 0.5
    sine_amplitude_after: float | None = None
    sine_omega_after: float | None = None
    regime_change_time: float | None = None
    regime_change_fraction: float = 0.5

    initial_theta_l: float = 0.0
    initial_theta_l_dot: float = 0.0
    initial_theta_m: float = 0.0
    initial_theta_m_dot: float = 0.0

    kp: float = 0.12
    ki: float = 0.0
    kd: float = 0.005
    u_min: float = -2.0
    u_max: float = 2.0
    integral_limit: float = 0.5
    disable_gravity_feedforward: bool = True

    I_scale: float = 1.0
    J_scale: float = 1.0
    k_scale: float = 1.0
    k_scale_after: float | None = None
    m0gl_scale: float = 1.0
    disturbance_type: str = "none"
    disturbance_location: str = "load"
    disturbance_amplitude: float = 0.0
    disturbance_frequency: float = 1.0
    disturbance_start_time: float = 5.0
    process_noise_std: float = 0.0
    measurement_noise_std: float = 0.0

    out_dir: str = "artifacts/flexible_joint_siso_pid"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a small-angle SISO flexible-joint experiment: motor torque input, "
            "load-angle output, model-free PID controller."
        )
    )
    parser.add_argument("--out-dir", type=str, default=FlexibleJointSISOConfig.out_dir)
    parser.add_argument("--dt", type=float, default=FlexibleJointSISOConfig.dt)
    parser.add_argument("--horizon-seconds", type=float, default=FlexibleJointSISOConfig.horizon_seconds)
    parser.add_argument("--seed", type=int, default=FlexibleJointSISOConfig.seed)
    parser.add_argument("--reference-final", type=float, default=FlexibleJointSISOConfig.reference_final)
    parser.add_argument("--reference-profile", type=str, choices=("step", "smooth", "sine"), default=FlexibleJointSISOConfig.reference_profile)
    parser.add_argument("--reference-start-time", type=float, default=FlexibleJointSISOConfig.reference_start_time)
    parser.add_argument("--reference-rise-time", type=float, default=FlexibleJointSISOConfig.reference_rise_time)
    parser.add_argument("--sine-amplitude", type=float, default=FlexibleJointSISOConfig.sine_amplitude)
    parser.add_argument("--sine-omega", type=float, default=FlexibleJointSISOConfig.sine_omega)
    parser.add_argument("--sine-amplitude-after", type=float, default=None)
    parser.add_argument("--sine-omega-after", type=float, default=None)
    parser.add_argument("--regime-change-time", type=float, default=None)
    parser.add_argument("--regime-change-fraction", type=float, default=FlexibleJointSISOConfig.regime_change_fraction)
    parser.add_argument("--initial-theta-l", type=float, default=FlexibleJointSISOConfig.initial_theta_l)
    parser.add_argument("--initial-theta-l-dot", type=float, default=FlexibleJointSISOConfig.initial_theta_l_dot)
    parser.add_argument("--initial-theta-m", type=float, default=FlexibleJointSISOConfig.initial_theta_m)
    parser.add_argument("--initial-theta-m-dot", type=float, default=FlexibleJointSISOConfig.initial_theta_m_dot)
    parser.add_argument("--kp", type=float, default=FlexibleJointSISOConfig.kp)
    parser.add_argument("--ki", type=float, default=FlexibleJointSISOConfig.ki)
    parser.add_argument("--kd", type=float, default=FlexibleJointSISOConfig.kd)
    parser.add_argument("--u-min", type=float, default=FlexibleJointSISOConfig.u_min)
    parser.add_argument("--u-max", type=float, default=FlexibleJointSISOConfig.u_max)
    parser.add_argument("--integral-limit", type=float, default=FlexibleJointSISOConfig.integral_limit)
    parser.add_argument("--enable-gravity-feedforward", action="store_true")
    parser.add_argument("--disable-gravity-feedforward", action="store_true")
    parser.add_argument("--I-scale", type=float, default=FlexibleJointSISOConfig.I_scale)
    parser.add_argument("--J-scale", type=float, default=FlexibleJointSISOConfig.J_scale)
    parser.add_argument("--k-scale", type=float, default=FlexibleJointSISOConfig.k_scale)
    parser.add_argument("--k-scale-after", type=float, default=None)
    parser.add_argument("--m0gl-scale", type=float, default=FlexibleJointSISOConfig.m0gl_scale)
    parser.add_argument("--disturbance-type", type=str, default=FlexibleJointSISOConfig.disturbance_type)
    parser.add_argument("--disturbance-location", type=str, default=FlexibleJointSISOConfig.disturbance_location)
    parser.add_argument("--disturbance-amplitude", type=float, default=FlexibleJointSISOConfig.disturbance_amplitude)
    parser.add_argument("--disturbance-frequency", type=float, default=FlexibleJointSISOConfig.disturbance_frequency)
    parser.add_argument("--disturbance-start-time", type=float, default=FlexibleJointSISOConfig.disturbance_start_time)
    parser.add_argument("--process-noise-std", type=float, default=FlexibleJointSISOConfig.process_noise_std)
    parser.add_argument("--measurement-noise-std", type=float, default=FlexibleJointSISOConfig.measurement_noise_std)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> FlexibleJointSISOConfig:
    return FlexibleJointSISOConfig(
        dt=float(args.dt),
        horizon_seconds=float(args.horizon_seconds),
        seed=int(args.seed),
        reference_final=float(args.reference_final),
        reference_profile=str(args.reference_profile),
        reference_start_time=float(args.reference_start_time),
        reference_rise_time=float(args.reference_rise_time),
        sine_amplitude=float(args.sine_amplitude),
        sine_omega=float(args.sine_omega),
        sine_amplitude_after=None if args.sine_amplitude_after is None else float(args.sine_amplitude_after),
        sine_omega_after=None if args.sine_omega_after is None else float(args.sine_omega_after),
        regime_change_time=None if args.regime_change_time is None else float(args.regime_change_time),
        regime_change_fraction=float(args.regime_change_fraction),
        initial_theta_l=float(args.initial_theta_l),
        initial_theta_l_dot=float(args.initial_theta_l_dot),
        initial_theta_m=float(args.initial_theta_m),
        initial_theta_m_dot=float(args.initial_theta_m_dot),
        kp=float(args.kp),
        ki=float(args.ki),
        kd=float(args.kd),
        u_min=float(args.u_min),
        u_max=float(args.u_max),
        integral_limit=float(args.integral_limit),
        disable_gravity_feedforward=not bool(args.enable_gravity_feedforward) or bool(args.disable_gravity_feedforward),
        I_scale=float(args.I_scale),
        J_scale=float(args.J_scale),
        k_scale=float(args.k_scale),
        k_scale_after=None if args.k_scale_after is None else float(args.k_scale_after),
        m0gl_scale=float(args.m0gl_scale),
        disturbance_type=str(args.disturbance_type),
        disturbance_location=str(args.disturbance_location),
        disturbance_amplitude=float(args.disturbance_amplitude),
        disturbance_frequency=float(args.disturbance_frequency),
        disturbance_start_time=float(args.disturbance_start_time),
        process_noise_std=float(args.process_noise_std),
        measurement_noise_std=float(args.measurement_noise_std),
        out_dir=str(args.out_dir),
    )


def build_reference_profile(config: FlexibleJointSISOConfig, t: np.ndarray) -> np.ndarray:
    r0 = float(config.reference_initial)
    r1 = float(config.reference_final)
    t0 = float(config.reference_start_time)

    if config.reference_profile == "sine":
        change_time = regime_change_time(config)
        if change_time is None or (config.sine_amplitude_after is None and config.sine_omega_after is None):
            return r0 + float(config.sine_amplitude) * np.sin(float(config.sine_omega) * t)

        amp_before = float(config.sine_amplitude)
        omega_before = float(config.sine_omega)
        amp_after = amp_before if config.sine_amplitude_after is None else float(config.sine_amplitude_after)
        omega_after = omega_before if config.sine_omega_after is None else float(config.sine_omega_after)

        reference = r0 + amp_before * np.sin(omega_before * t)
        after_mask = t >= change_time
        old_at_change = amp_before * np.sin(omega_before * change_time)
        clipped = np.clip(old_at_change / max(abs(amp_after), 1e-9), -1.0, 1.0)
        phase0 = float(np.arcsin(clipped))
        old_slope = amp_before * omega_before * np.cos(omega_before * change_time)
        if old_slope * (amp_after * omega_after * np.cos(phase0)) < 0.0:
            phase0 = float(np.pi - phase0)
        reference[after_mask] = r0 + amp_after * np.sin(omega_after * (t[after_mask] - change_time) + phase0)
        return reference

    if config.reference_profile == "step":
        return np.where(t >= t0, r1, r0).astype(float)

    if config.reference_profile != "smooth":
        raise ValueError(f"Unknown reference_profile: {config.reference_profile}")

    tr = max(float(config.reference_rise_time), config.dt)

    s = np.clip((t - t0) / tr, 0.0, 1.0)
    smooth = 0.5 - 0.5 * np.cos(np.pi * s)
    return r0 + (r1 - r0) * smooth


def regime_change_time(config: FlexibleJointSISOConfig) -> float | None:
    has_change = (
        config.sine_amplitude_after is not None
        or config.sine_omega_after is not None
        or config.k_scale_after is not None
    )
    if not has_change:
        return None
    if config.regime_change_time is not None:
        return float(config.regime_change_time)
    return float(config.regime_change_fraction) * float(config.horizon_seconds)


def run_flexible_joint_siso_pid(config: FlexibleJointSISOConfig) -> dict:
    rng = np.random.default_rng(config.seed)
    dynamics_config = FlexibleJointDynamicsConfig(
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
    plant = FlexibleJointPlant(dynamics_config)
    controller_config = LoadAnglePIDConfig(
        dt=config.dt,
        u_min=config.u_min,
        u_max=config.u_max,
        integral_limit=config.integral_limit,
        use_gravity_feedforward=not config.disable_gravity_feedforward,
    )
    if config.disable_gravity_feedforward:
        controller = LoadAnglePIDController(controller_config)
    else:
        controller = LoadAngleGravityPIDController(controller_config)
    gains = PIDGains(kp=config.kp, ki=config.ki, kd=config.kd)

    n_steps = int(round(config.horizon_seconds / config.dt))
    t = np.arange(n_steps, dtype=float) * config.dt
    reference = build_reference_profile(config, t)
    change_time = regime_change_time(config)
    initial_state = np.array(
        [
            config.initial_theta_l,
            config.initial_theta_l_dot,
            config.initial_theta_m,
            config.initial_theta_m_dot,
        ],
        dtype=float,
    )
    state = plant.reset(state=initial_state, seed=config.seed)
    controller.reset()

    state_hist = np.zeros((n_steps, 4), dtype=float)
    y_meas_hist = np.zeros(n_steps, dtype=float)
    ydot_meas_hist = np.zeros(n_steps, dtype=float)
    u_hist = np.zeros(n_steps, dtype=float)
    u_ff_hist = np.zeros(n_steps, dtype=float)
    u_pid_hist = np.zeros(n_steps, dtype=float)
    error_hist = np.zeros(n_steps, dtype=float)
    saturated_hist = np.zeros(n_steps, dtype=bool)
    disturbance_hist = np.zeros(n_steps, dtype=float)
    k_scale_hist = np.zeros(n_steps, dtype=float)
    plant_regime_changed = False

    for k in range(n_steps):
        current_t = float(t[k])
        if (
            config.k_scale_after is not None
            and change_time is not None
            and (not plant_regime_changed)
            and current_t >= change_time
        ):
            plant.config.k_scale = float(config.k_scale_after)
            plant._set_effective_params()
            plant_regime_changed = True

        measured_theta = float(state[0] + rng.normal(0.0, config.measurement_noise_std))
        measured_theta_dot = float(state[1])
        if config.disable_gravity_feedforward:
            u, aux = controller.step(
                reference=float(reference[k]),
                measured_theta_l=measured_theta,
                measured_theta_l_dot=measured_theta_dot,
                gains=gains,
            )
        else:
            u, aux = controller.step(
                reference=float(reference[k]),
                measured_theta_l=measured_theta,
                measured_theta_l_dot=measured_theta_dot,
                gains=gains,
                m0gl=plant.m0gl,
            )
        next_state = plant.step(u)

        state_hist[k] = next_state
        y_meas_hist[k] = measured_theta
        ydot_meas_hist[k] = measured_theta_dot
        u_hist[k] = u
        u_ff_hist[k] = aux["u_ff"]
        u_pid_hist[k] = aux["u_pid"]
        error_hist[k] = float(reference[k] - next_state[0])
        saturated_hist[k] = bool(aux["saturated"])
        disturbance_hist[k] = plant.disturbance(current_t)
        k_scale_hist[k] = float(plant.config.k_scale)
        state = next_state

    metrics = compute_metrics(t, reference, state_hist, error_hist, u_hist, saturated_hist)
    phase_metrics = compute_phase_metrics(
        t=t,
        reference=reference,
        state_hist=state_hist,
        error=error_hist,
        control=u_hist,
        saturated=saturated_hist,
        change_time=change_time,
    )
    rollout = {
        "t": t,
        "reference": reference,
        "state": state_hist,
        "theta_l": state_hist[:, 0],
        "theta_l_dot": state_hist[:, 1],
        "theta_m": state_hist[:, 2],
        "theta_m_dot": state_hist[:, 3],
        "theta_l_measured": y_meas_hist,
        "theta_l_dot_measured": ydot_meas_hist,
        "u": u_hist,
        "u_ff": u_ff_hist,
        "u_pid": u_pid_hist,
        "error": error_hist,
        "saturated": saturated_hist,
        "disturbance": disturbance_hist,
        "k_scale": k_scale_hist,
        "metrics": metrics,
        "phase_metrics": phase_metrics,
        "regime_change_time": change_time,
    }
    return rollout


def compute_metrics(
    t: np.ndarray,
    reference: np.ndarray,
    state_hist: np.ndarray,
    error: np.ndarray,
    control: np.ndarray,
    saturated: np.ndarray,
) -> dict:
    theta_l = state_hist[:, 0]
    theta_m = state_hist[:, 2]
    dt = float(t[1] - t[0]) if len(t) > 1 else 1.0
    error_scale = max(
        abs(float(reference[-1] - reference[0])),
        abs(float(error[0])),
        float(np.max(np.abs(reference))),
        1e-6,
    )
    final_ref = float(reference[-1])
    abs_error = np.abs(error)

    settle_band = max(0.02 * error_scale, 0.002)
    settled_time = None
    transition_done_idx = int(np.argmax(np.abs(reference - final_ref) <= 0.01 * error_scale))
    if abs(float(reference[transition_done_idx] - final_ref)) > 0.01 * error_scale:
        transition_done_idx = 0
    for idx in range(transition_done_idx, len(t)):
        if np.all(np.abs(error[idx:]) <= settle_band):
            settled_time = float(t[idx])
            break

    steady_start = int(0.8 * len(t))
    steady_error = error[steady_start:]
    return {
        "iae": float(np.sum(abs_error) * dt),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "max_abs_error": float(np.max(abs_error)),
        "terminal_error": float(error[-1]),
        "steady_abs_error": float(np.mean(abs_error[steady_start:])),
        "steady_rmse": float(np.sqrt(np.mean(steady_error**2))),
        "max_abs_error_ratio": float(np.max(abs_error) / error_scale),
        "overshoot_pct": float(max(0.0, np.max(theta_l) - final_ref) / error_scale * 100.0),
        "settling_time_seconds": settled_time,
        "max_abs_control": float(np.max(np.abs(control))),
        "saturation_fraction": float(np.mean(saturated)),
        "max_abs_flex_deflection": float(np.max(np.abs(theta_l - theta_m))),
    }


def compute_phase_metrics(
    *,
    t: np.ndarray,
    reference: np.ndarray,
    state_hist: np.ndarray,
    error: np.ndarray,
    control: np.ndarray,
    saturated: np.ndarray,
    change_time: float | None,
) -> dict:
    if change_time is None:
        return {}
    before = t < change_time
    after = t >= change_time
    out = {}
    if np.any(before):
        out["before_change"] = compute_metrics(
            t=t[before],
            reference=reference[before],
            state_hist=state_hist[before],
            error=error[before],
            control=control[before],
            saturated=saturated[before],
        )
    if np.any(after):
        out["after_change"] = compute_metrics(
            t=t[after],
            reference=reference[after],
            state_hist=state_hist[after],
            error=error[after],
            control=control[after],
            saturated=saturated[after],
        )
    return out


def save_plot(rollout: dict, config: FlexibleJointSISOConfig, out_path: Path) -> None:
    t = rollout["t"]
    theta_l = rollout["theta_l"]
    theta_m = rollout["theta_m"]
    reference = rollout["reference"]
    error = rollout["error"]
    u = rollout["u"]
    u_ff = rollout["u_ff"]
    u_pid = rollout["u_pid"]
    disturbance = rollout["disturbance"]
    change_time = rollout.get("regime_change_time")

    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    fig.suptitle("Flexible-Joint SISO Load-Angle PID", fontsize=14)

    axes[0].plot(t, reference, color="#000000", linestyle="--", linewidth=2.0, label="reference")
    axes[0].plot(t, theta_l, color="#0072B2", linewidth=2.0, label="theta_l load")
    axes[0].plot(t, theta_m, color="#D55E00", linewidth=1.5, label="theta_m motor")
    axes[0].set_ylabel("angle (rad)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(t, error, color="#CC79A7", linewidth=1.8, label="tracking error")
    axes[1].axhline(0.0, color="#000000", linewidth=0.8)
    axes[1].set_ylabel("error (rad)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    axes[2].plot(t, theta_l - theta_m, color="#009E73", linewidth=1.8, label="elastic deflection")
    axes[2].set_ylabel("theta_l-theta_m")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="best")

    axes[3].plot(t, u, color="#0072B2", linewidth=1.8, label="u total")
    if np.max(np.abs(u_ff)) > 0.0:
        axes[3].plot(t, u_ff, color="#E69F00", linestyle="--", linewidth=1.4, label="u_ff gravity")
    axes[3].plot(t, u_pid, color="#56B4E9", linestyle=":", linewidth=1.6, label="u_pid")
    if np.max(np.abs(disturbance)) > 0.0:
        axes[3].plot(t, disturbance, color="#D55E00", alpha=0.8, linewidth=1.2, label="disturbance")
    axes[3].axhline(config.u_max, color="#000000", linewidth=0.8, alpha=0.4)
    axes[3].axhline(config.u_min, color="#000000", linewidth=0.8, alpha=0.4)
    axes[3].set_xlabel("time (s)")
    axes[3].set_ylabel("torque")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="best")

    if change_time is not None:
        for ax in axes:
            ax.axvline(float(change_time), color="#000000", linestyle=":", linewidth=1.1, alpha=0.7)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    config = build_config(parse_args())
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rollout = run_flexible_joint_siso_pid(config)
    plot_path = out_dir / "flexible_joint_siso_pid.png"
    save_plot(rollout, config, plot_path)

    summary = {
        "object_definition": {
            "input": "motor torque u",
            "output": "load angle theta_l",
            "state": ["theta_l", "theta_l_dot", "theta_m", "theta_m_dot"],
            "reference": f"small {config.reference_profile} load-angle command",
            "controller": (
                "model-free PID with derivative on load angular velocity"
                if config.disable_gravity_feedforward
                else "gravity-feedforward PID with derivative on load angular velocity"
            ),
        },
        "config": asdict(config),
        "metrics": rollout["metrics"],
        "phase_metrics": rollout["phase_metrics"],
        "regime_change_time": rollout["regime_change_time"],
        "plot_path": str(plot_path),
    }
    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Flexible Joint SISO PID ===")
    print("Object: motor torque u -> load angle theta_l")
    print(f"PID gains: Kp={config.kp:.4f}, Ki={config.ki:.4f}, Kd={config.kd:.4f}")
    print(f"Model gravity feedforward: {not config.disable_gravity_feedforward}")
    for key, value in rollout["metrics"].items():
        print(f"{key}: {value}")
    if rollout["phase_metrics"]:
        print("Phase metrics:")
        for phase, metrics in rollout["phase_metrics"].items():
            print(f"  {phase}:")
            for key in ("rmse", "steady_rmse", "max_abs_error_ratio", "max_abs_flex_deflection", "saturation_fraction"):
                if key in metrics:
                    print(f"    {key}: {metrics[key]}")
    print(f"Saved plot: {plot_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
