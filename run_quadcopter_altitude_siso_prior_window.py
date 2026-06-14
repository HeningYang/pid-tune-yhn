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

from demo_build.frequency_candidates import identify_frequency_response
from demo_build.identification import RelayIdentificationConfig
from demo_build.multiobjective_frequency_prior import (
    MultiObjectivePIDPriorConfig,
    optimize_multiobjective_pid_prior,
)
from quadcopter_env.altitude_siso import AltitudeSISOConfig, AltitudeSISOPlant
from run_window_pid_tuner import (
    PROBLEM_TO_CODE,
    WindowPIDTunerConfig,
    close_previous_history_event,
    compute_window_metrics,
    select_window_update,
    startup_guard_release_ready,
    write_event_csv,
)
from srail_env.pid import PIDConfig


@dataclass
class AltitudeSISOPriorWindowConfig:
    dt: float = 0.02
    n_steps: int = 6000
    seed: int = 0
    setpoint: float = 1.5
    setpoint_ramp_seconds: float = 3.0

    mass: float = 0.65
    gravity: float = 9.81
    motor_tau: float = 0.16
    thrust_efficiency: float = 1.0
    velocity_damping: float = 0.18
    command_delay_seconds: float = 0.06
    thrust_min: float = 0.0
    thrust_max: float = 18.0

    mass_scale_after: float | None = 1.30
    thrust_efficiency_after: float | None = 0.82
    motor_tau_after: float | None = 0.23
    operating_change_fraction: float = 0.5
    vertical_disturbance_acc: float = -1.2
    vertical_disturbance_fraction: float = 0.5
    measurement_noise_std: float = 0.0
    measurement_noise_std_after: float | None = 0.015
    measurement_noise_change_fraction: float = 0.5

    identification_steps: int = 7000
    identification_max_steps: int = 11000
    relay_amplitude: float = 1.8
    relay_hysteresis: float = 0.035
    relay_integrator_gain: float = 0.035
    identification_search_amplitudes: tuple[float, ...] = (1.2, 1.8, 2.5, 3.2)
    identification_search_hysteresis: tuple[float, ...] = (0.025, 0.04, 0.06)
    identification_search_integrator_gains: tuple[float, ...] = (0.0, 0.02, 0.04)

    frf_nperseg: int = 512
    coherence_threshold: float = 0.25
    frf_w_min: float = 0.25
    frf_w_max: float = 8.0

    kp_max: float = 6.0
    ki_max: float = 1.2
    kd_max: float = 6.0
    pid_filter_n: float = 35.0
    phase_margin_deg: float = 70.0
    gain_margin: float = 2.5
    multiobjective_samples: int = 9000
    multiobjective_elite: int = 14
    multiobjective_refine_rounds: int = 9
    multiobjective_ms_max: float = 1.90
    multiobjective_mt_max: float = 1.55
    multiobjective_kd_floor: float = 3.0
    multiobjective_kp_floor: float = 5.0
    multiobjective_kp_floor_weight: float = 30.0
    multiobjective_ki_kp_ratio_target: float = 0.12
    multiobjective_ki_kp_ratio_weight: float = 450.0
    multiobjective_step_fraction: float = 1.05
    multiobjective_step_weight: float = 2.0

    run_fixed_prior: bool = True
    run_plain_window: bool = True
    run_frequency_constrained_window: bool = True

    window_seconds: float = 8.0
    update_seconds: float = 4.0
    min_window_seconds: float = 8.0
    startup_guard_max_seconds: float = 34.0
    kp_trust_min_scale: float = 0.70
    kp_trust_max_scale: float = 1.45
    ki_kp_ratio_min_scale: float = 0.45
    ki_kp_ratio_max_scale: float = 1.90
    kd_kp_ratio_min_scale: float = 0.55
    kd_kp_ratio_max_scale: float = 1.60

    out_dir: str = "artifacts/quadcopter_altitude_siso_prior_window"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hand-written quadcopter altitude SISO: FRF prior PID + window-level tuning."
    )
    parser.add_argument("--out-dir", type=str, default=AltitudeSISOPriorWindowConfig.out_dir)
    parser.add_argument("--seed", type=int, default=AltitudeSISOPriorWindowConfig.seed)
    parser.add_argument("--dt", type=float, default=AltitudeSISOPriorWindowConfig.dt)
    parser.add_argument("--n-steps", type=int, default=AltitudeSISOPriorWindowConfig.n_steps)
    parser.add_argument("--setpoint", type=float, default=AltitudeSISOPriorWindowConfig.setpoint)
    parser.add_argument("--setpoint-ramp-seconds", type=float, default=AltitudeSISOPriorWindowConfig.setpoint_ramp_seconds)
    parser.add_argument("--mass", type=float, default=AltitudeSISOPriorWindowConfig.mass)
    parser.add_argument("--motor-tau", type=float, default=AltitudeSISOPriorWindowConfig.motor_tau)
    parser.add_argument("--thrust-efficiency", type=float, default=AltitudeSISOPriorWindowConfig.thrust_efficiency)
    parser.add_argument("--velocity-damping", type=float, default=AltitudeSISOPriorWindowConfig.velocity_damping)
    parser.add_argument("--command-delay-seconds", type=float, default=AltitudeSISOPriorWindowConfig.command_delay_seconds)
    parser.add_argument("--thrust-max", type=float, default=AltitudeSISOPriorWindowConfig.thrust_max)
    parser.add_argument("--mass-scale-after", type=float, default=AltitudeSISOPriorWindowConfig.mass_scale_after)
    parser.add_argument("--thrust-efficiency-after", type=float, default=AltitudeSISOPriorWindowConfig.thrust_efficiency_after)
    parser.add_argument("--motor-tau-after", type=float, default=AltitudeSISOPriorWindowConfig.motor_tau_after)
    parser.add_argument("--operating-change-fraction", type=float, default=AltitudeSISOPriorWindowConfig.operating_change_fraction)
    parser.add_argument("--vertical-disturbance-acc", type=float, default=AltitudeSISOPriorWindowConfig.vertical_disturbance_acc)
    parser.add_argument("--vertical-disturbance-fraction", type=float, default=AltitudeSISOPriorWindowConfig.vertical_disturbance_fraction)
    parser.add_argument("--measurement-noise-std-after", type=float, default=AltitudeSISOPriorWindowConfig.measurement_noise_std_after)
    parser.add_argument("--measurement-noise-change-fraction", type=float, default=AltitudeSISOPriorWindowConfig.measurement_noise_change_fraction)
    parser.add_argument("--window-seconds", type=float, default=AltitudeSISOPriorWindowConfig.window_seconds)
    parser.add_argument("--update-seconds", type=float, default=AltitudeSISOPriorWindowConfig.update_seconds)
    parser.add_argument("--multiobjective-samples", type=int, default=AltitudeSISOPriorWindowConfig.multiobjective_samples)
    parser.add_argument("--multiobjective-kd-floor", type=float, default=AltitudeSISOPriorWindowConfig.multiobjective_kd_floor)
    parser.add_argument("--multiobjective-kp-floor", type=float, default=AltitudeSISOPriorWindowConfig.multiobjective_kp_floor)
    parser.add_argument("--multiobjective-step-fraction", type=float, default=AltitudeSISOPriorWindowConfig.multiobjective_step_fraction)
    parser.add_argument("--multiobjective-step-weight", type=float, default=AltitudeSISOPriorWindowConfig.multiobjective_step_weight)
    parser.add_argument("--skip-plain-window", action="store_true")
    parser.add_argument("--skip-frequency-window", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> AltitudeSISOPriorWindowConfig:
    return AltitudeSISOPriorWindowConfig(
        dt=float(args.dt),
        n_steps=int(args.n_steps),
        seed=int(args.seed),
        setpoint=float(args.setpoint),
        setpoint_ramp_seconds=float(args.setpoint_ramp_seconds),
        mass=float(args.mass),
        motor_tau=float(args.motor_tau),
        thrust_efficiency=float(args.thrust_efficiency),
        velocity_damping=float(args.velocity_damping),
        command_delay_seconds=float(args.command_delay_seconds),
        thrust_max=float(args.thrust_max),
        mass_scale_after=None if args.mass_scale_after is None else float(args.mass_scale_after),
        thrust_efficiency_after=None
        if args.thrust_efficiency_after is None
        else float(args.thrust_efficiency_after),
        motor_tau_after=None if args.motor_tau_after is None else float(args.motor_tau_after),
        operating_change_fraction=float(args.operating_change_fraction),
        vertical_disturbance_acc=float(args.vertical_disturbance_acc),
        vertical_disturbance_fraction=float(args.vertical_disturbance_fraction),
        measurement_noise_std_after=None
        if args.measurement_noise_std_after is None
        else float(args.measurement_noise_std_after),
        measurement_noise_change_fraction=float(args.measurement_noise_change_fraction),
        window_seconds=float(args.window_seconds),
        update_seconds=float(args.update_seconds),
        multiobjective_samples=int(args.multiobjective_samples),
        multiobjective_kd_floor=float(args.multiobjective_kd_floor),
        multiobjective_kp_floor=float(args.multiobjective_kp_floor),
        multiobjective_step_fraction=float(args.multiobjective_step_fraction),
        multiobjective_step_weight=float(args.multiobjective_step_weight),
        run_plain_window=not bool(args.skip_plain_window),
        run_frequency_constrained_window=not bool(args.skip_frequency_window),
        out_dir=str(args.out_dir),
    )


def build_plant_config(config: AltitudeSISOPriorWindowConfig) -> AltitudeSISOConfig:
    return AltitudeSISOConfig(
        dt=float(config.dt),
        mass=float(config.mass),
        gravity=float(config.gravity),
        motor_tau=float(config.motor_tau),
        thrust_efficiency=float(config.thrust_efficiency),
        velocity_damping=float(config.velocity_damping),
        command_delay_seconds=float(config.command_delay_seconds),
        thrust_min=float(config.thrust_min),
        thrust_max=float(config.thrust_max),
    )


def delta_thrust_bounds(config: AltitudeSISOPriorWindowConfig) -> tuple[float, float]:
    hover = float(config.mass * config.gravity)
    return float(config.thrust_min - hover), float(config.thrust_max - hover)


def build_pid_config(config: AltitudeSISOPriorWindowConfig) -> PIDConfig:
    u_min, u_max = delta_thrust_bounds(config)
    return PIDConfig(
        dt=float(config.dt),
        u_min=u_min,
        u_max=u_max,
        i_min=-6.0,
        i_max=6.0,
        derivative_on_measurement=True,
    )


class FilteredPIDController:
    """PID used by the altitude channel with the same filtered-D form as the FRF design."""

    def __init__(self, config: PIDConfig, *, derivative_filter_n: float):
        self.config = config
        self.derivative_filter_n = max(float(derivative_filter_n), 1e-6)
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_output = 0.0
        self.filtered_derivative = 0.0
        self.has_prev = False

    def step(self, *, error: float, gains: tuple[float, float, float], output: float | None = None) -> float:
        kp, ki, kd = (float(x) for x in gains)
        dt = float(self.config.dt)
        error = float(error)
        previous_integral = self.integral
        self.integral += error * dt
        self.integral = self._clip_integral(self.integral)

        if not self.has_prev:
            raw_derivative = 0.0
            self.has_prev = True
        elif self.config.derivative_on_measurement and output is not None:
            raw_derivative = -(float(output) - self.prev_output) / dt
        else:
            raw_derivative = (float(error) - self.prev_error) / dt

        alpha = float(np.exp(-self.derivative_filter_n * dt))
        self.filtered_derivative = alpha * self.filtered_derivative + (1.0 - alpha) * raw_derivative
        u = kp * error + ki * self.integral + kd * self.filtered_derivative
        u_clipped = self._clip_output(u)
        if (
            (u > u_clipped and error > 0.0)
            or (u < u_clipped and error < 0.0)
        ):
            self.integral = previous_integral
            u = kp * error + ki * self.integral + kd * self.filtered_derivative
            u_clipped = self._clip_output(u)

        self.prev_error = error
        if output is not None:
            self.prev_output = float(output)
        return float(u_clipped)

    def _clip_integral(self, value: float) -> float:
        out = float(value)
        if self.config.i_min is not None:
            out = max(float(self.config.i_min), out)
        if self.config.i_max is not None:
            out = min(float(self.config.i_max), out)
        return out

    def _clip_output(self, value: float) -> float:
        out = float(value)
        if self.config.u_min is not None:
            out = max(float(self.config.u_min), out)
        if self.config.u_max is not None:
            out = min(float(self.config.u_max), out)
        return out


def build_window_config(
    config: AltitudeSISOPriorWindowConfig,
    *,
    init_gains: np.ndarray,
    use_frequency_prior_constraints: bool,
) -> WindowPIDTunerConfig:
    u_min, u_max = delta_thrust_bounds(config)
    return WindowPIDTunerConfig(
        dt=float(config.dt),
        n_steps=int(config.n_steps),
        seed=int(config.seed),
        setpoint=float(config.setpoint),
        init_kp=float(init_gains[0]),
        init_ki=float(init_gains[1]),
        init_kd=float(init_gains[2]),
        kp_max=float(config.kp_max),
        ki_max=float(config.ki_max),
        kd_max=float(config.kd_max),
        u_min=float(u_min),
        u_max=float(u_max),
        i_min=-6.0,
        i_max=6.0,
        window_seconds=float(config.window_seconds),
        update_seconds=float(config.update_seconds),
        min_window_seconds=float(config.min_window_seconds),
        max_delta_kp=0.35,
        max_delta_ki=0.045,
        max_delta_kd=0.16,
        kp_step_fraction=0.06,
        ki_step_fraction=0.11,
        kd_step_fraction=0.08,
        min_kp_step=0.035,
        min_ki_step=0.006,
        min_kd_step=0.035,
        good_avg_error_ratio=0.030,
        good_steady_error_ratio=0.022,
        slow_avg_error_ratio=0.070,
        steady_error_ratio=0.035,
        overshoot_pct_threshold=8.0,
        good_overshoot_pct=4.0,
        use_startup_guard=True,
        startup_guard_max_seconds=float(config.startup_guard_max_seconds),
        startup_release_avg_error_ratio=0.055,
        startup_release_steady_error_ratio=0.040,
        startup_release_overshoot_pct=5.0,
        use_frequency_prior_constraints=bool(use_frequency_prior_constraints),
        kp_trust_min_scale=float(config.kp_trust_min_scale),
        kp_trust_max_scale=float(config.kp_trust_max_scale),
        ki_kp_ratio_min_scale=float(config.ki_kp_ratio_min_scale),
        ki_kp_ratio_max_scale=float(config.ki_kp_ratio_max_scale),
        kd_kp_ratio_min_scale=float(config.kd_kp_ratio_min_scale),
        kd_kp_ratio_max_scale=float(config.kd_kp_ratio_max_scale),
        saturation_mean_u_ratio=0.92,
        saturation_sample_ratio=0.55,
        operating_transition_guard_seconds=18.0,
    )


def operating_change_step(config: AltitudeSISOPriorWindowConfig, n_steps: int) -> int | None:
    has_change = any(
        value is not None
        for value in (config.mass_scale_after, config.thrust_efficiency_after, config.motor_tau_after)
    )
    if not has_change:
        return None
    return int(np.clip(round(float(config.operating_change_fraction) * int(n_steps)), 0, int(n_steps)))


def disturbance_profile(config: AltitudeSISOPriorWindowConfig, n_steps: int) -> np.ndarray:
    d = np.zeros(int(n_steps), dtype=np.float32)
    if abs(float(config.vertical_disturbance_acc)) > 1e-12:
        start = int(np.clip(round(float(config.vertical_disturbance_fraction) * int(n_steps)), 0, int(n_steps)))
        d[start:] = float(config.vertical_disturbance_acc)
    return d


def noise_profile(config: AltitudeSISOPriorWindowConfig, n_steps: int) -> np.ndarray:
    sigma = np.full(int(n_steps), float(config.measurement_noise_std), dtype=np.float32)
    if config.measurement_noise_std_after is not None:
        start = int(np.clip(round(float(config.measurement_noise_change_fraction) * int(n_steps)), 0, int(n_steps)))
        sigma[start:] = float(config.measurement_noise_std_after)
    return sigma


def apply_operating_change(plant: AltitudeSISOPlant, config: AltitudeSISOPriorWindowConfig) -> None:
    if config.motor_tau_after is not None:
        plant.config.motor_tau = float(config.motor_tau_after)
    if config.thrust_efficiency_after is not None:
        plant.config.thrust_efficiency = float(config.thrust_efficiency_after)


def mass_at(config: AltitudeSISOPriorWindowConfig, *, changed: bool) -> float:
    if changed and config.mass_scale_after is not None:
        return float(config.mass) * float(config.mass_scale_after)
    return float(config.mass)


def reference_profile(config: AltitudeSISOPriorWindowConfig, n_steps: int) -> np.ndarray:
    t = np.arange(int(n_steps), dtype=np.float32) * float(config.dt)
    target = float(config.setpoint)
    ramp_seconds = max(0.0, float(config.setpoint_ramp_seconds))
    if ramp_seconds <= 1e-12:
        return np.full(int(n_steps), target, dtype=np.float32)

    tau = np.clip(t / ramp_seconds, 0.0, 1.0)
    smooth = tau * tau * (3.0 - 2.0 * tau)
    return (target * smooth).astype(np.float32)


def rollout_with_relay_identification_altitude(
    config: AltitudeSISOPriorWindowConfig,
    ident_config: RelayIdentificationConfig,
    *,
    n_steps: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    plant = AltitudeSISOPlant(build_plant_config(config))
    current_z = plant.reset(z0=0.0, v0=0.0)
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
    thrust = np.zeros(int(n_steps), dtype=np.float32)

    for k in range(int(n_steps)):
        measurement = float(current_z + rng.normal(0.0, float(config.measurement_noise_std)))
        error = setpoint - measurement
        if error > float(ident_config.hysteresis):
            relay_state = 1.0
        elif error < -float(ident_config.hysteresis):
            relay_state = -1.0
        integral += error * dt
        if ident_config.integral_limit is not None:
            limit = abs(float(ident_config.integral_limit))
            integral = float(np.clip(integral, -limit, limit))
        relay_u = float(ident_config.relay_amplitude) * relay_state
        u_delta = relay_u + float(ident_config.integrator_gain) * integral
        u_delta = float(np.clip(u_delta, *delta_thrust_bounds(config)))
        current_z = plant.step(u_delta)

        y[k] = float(current_z)
        y_meas[k] = measurement
        u[k] = u_delta
        u_probe[k] = relay_u
        e[k] = float(setpoint - current_z)
        thrust[k] = plant.thrust

    return finalize_rollout(
        t=t,
        r=r,
        y=y,
        y_meas=y_meas,
        u=u,
        e=e,
        kp=np.full_like(t, np.nan, dtype=np.float32),
        ki=np.full_like(t, np.nan, dtype=np.float32),
        kd=np.full_like(t, np.nan, dtype=np.float32),
        gains=np.asarray([np.nan, np.nan, np.nan], dtype=np.float32),
        disturbance=np.zeros_like(t, dtype=np.float32),
        thrust=thrust,
        update_flag=np.zeros_like(t, dtype=np.float32),
        problem_code=np.zeros_like(t, dtype=np.float32),
        extra={"u_probe": u_probe, "u_plant": u.copy(), "u_pid": np.zeros_like(u), "identification_mode": "relay"},
    )


def run_best_identification(config: AltitudeSISOPriorWindowConfig) -> tuple[dict, dict]:
    best_rollout: dict | None = None
    best_result: dict | None = None
    best_score = -np.inf
    for amplitude, hysteresis, integrator_gain in product(
        config.identification_search_amplitudes,
        config.identification_search_hysteresis,
        config.identification_search_integrator_gains,
    ):
        ident_config = RelayIdentificationConfig(
            dt=float(config.dt),
            relay_amplitude=float(amplitude),
            hysteresis=float(hysteresis),
            integrator_gain=float(integrator_gain),
            integral_limit=12.0,
            u_min=delta_thrust_bounds(config)[0],
            u_max=delta_thrust_bounds(config)[1],
        )
        rollout = rollout_with_relay_identification_altitude(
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


def build_multiobjective_config(config: AltitudeSISOPriorWindowConfig) -> MultiObjectivePIDPriorConfig:
    u_min, u_max = delta_thrust_bounds(config)
    return MultiObjectivePIDPriorConfig(
        kp_range=(0.0, float(config.kp_max)),
        ki_range=(0.0, float(config.ki_max)),
        kd_range=(0.0, float(config.kd_max)),
        pid_filter_n=float(config.pid_filter_n),
        num_global_samples=int(config.multiobjective_samples),
        num_elite=int(config.multiobjective_elite),
        num_refine_rounds=int(config.multiobjective_refine_rounds),
        seed=int(config.seed),
        phase_margin_min_deg=float(config.phase_margin_deg),
        gain_margin_min=float(config.gain_margin),
        ms_max=float(config.multiobjective_ms_max),
        mt_max=float(config.multiobjective_mt_max),
        phase_margin_weight=0.25,
        ms_weight=1.0,
        mt_weight=0.8,
        flexible_weight=0.25,
        control_weight=0.04,
        crossover_weight=0.02,
        kd_floor=float(config.multiobjective_kd_floor),
        kd_floor_weight=8.0,
        kp_floor=float(config.multiobjective_kp_floor),
        kp_floor_weight=float(config.multiobjective_kp_floor_weight),
        ki_kp_ratio_target=float(config.multiobjective_ki_kp_ratio_target),
        ki_kp_ratio_weight=float(config.multiobjective_ki_kp_ratio_weight),
        setpoint_for_step_check=float(config.setpoint),
        u_limit_for_step_check=max(abs(float(u_min)), abs(float(u_max))),
        step_control_fraction=float(config.multiobjective_step_fraction),
        step_control_weight=float(config.multiobjective_step_weight),
    )


def generate_prior_candidate(identification_result: dict, config: AltitudeSISOPriorWindowConfig) -> dict:
    candidate = optimize_multiobjective_pid_prior(
        identification_result,
        config=build_multiobjective_config(config),
        initial_candidates=None,
    )
    candidate["coherence"] = identification_result.get("coherence")
    candidate["fit_residual"] = candidate.get("objective")
    return candidate


def rollout_fixed_pid(config: AltitudeSISOPriorWindowConfig, gains: np.ndarray, *, seed_offset: int) -> dict:
    return rollout_altitude_pid(
        config=config,
        gains0=np.asarray(gains, dtype=np.float32),
        window_config=None,
        use_window_tuning=False,
        seed=int(config.seed) + int(seed_offset),
    )[0]


def rollout_window_pid(
    config: AltitudeSISOPriorWindowConfig,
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
    return rollout_altitude_pid(
        config=config,
        gains0=np.asarray(gains0, dtype=np.float32),
        window_config=window_config,
        use_window_tuning=True,
        seed=int(config.seed) + int(seed_offset),
    )


def rollout_altitude_pid(
    *,
    config: AltitudeSISOPriorWindowConfig,
    gains0: np.ndarray,
    window_config: WindowPIDTunerConfig | None,
    use_window_tuning: bool,
    seed: int,
) -> tuple[dict, list[dict]]:
    rng = np.random.default_rng(seed)
    n_steps = int(config.n_steps)
    plant = AltitudeSISOPlant(build_plant_config(config))
    pid = FilteredPIDController(build_pid_config(config), derivative_filter_n=float(config.pid_filter_n))
    current_z = plant.reset(z0=0.0, v0=0.0)
    pid.reset()

    t = np.arange(n_steps, dtype=np.float32) * float(config.dt)
    r = reference_profile(config, n_steps)
    disturbance = disturbance_profile(config, n_steps)
    noise = noise_profile(config, n_steps)
    switch = operating_change_step(config, n_steps)
    changed = False

    y = np.zeros(n_steps, dtype=np.float32)
    y_meas = np.zeros(n_steps, dtype=np.float32)
    u = np.zeros(n_steps, dtype=np.float32)
    e = np.zeros(n_steps, dtype=np.float32)
    thrust = np.zeros(n_steps, dtype=np.float32)
    mass_hist = np.zeros(n_steps, dtype=np.float32)
    eta_hist = np.zeros(n_steps, dtype=np.float32)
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
        if switch is not None and (not changed) and k >= switch:
            apply_operating_change(plant, config)
            if use_window_tuning:
                best_score = float("inf")
                best_gains = gains.copy()
            changed = True

        measurement = float(current_z + rng.normal(0.0, float(noise[k])))
        error = float(r[k]) - measurement
        u_delta = pid.step(error=error, gains=tuple(float(x) for x in gains), output=measurement)
        mass = mass_at(config, changed=changed)
        current_z = plant.step(
            u_delta,
            mass=mass,
            thrust_efficiency=float(plant.config.thrust_efficiency),
            vertical_disturbance_acc=float(disturbance[k]),
        )

        y[k] = float(current_z)
        y_meas[k] = measurement
        u[k] = float(u_delta)
        e[k] = float(r[k] - current_z)
        thrust[k] = float(plant.thrust)
        mass_hist[k] = float(mass)
        eta_hist[k] = float(plant.config.thrust_efficiency)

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
            operating_active = bool(switch is not None and 0 <= (k - switch) * float(config.dt) <= 18.0)
            metrics["setpoint_transition_active"] = False
            metrics["setpoint_transition_age"] = float("nan")
            metrics["operating_transition_active"] = operating_active
            metrics["operating_transition_age"] = float((k - switch) * float(config.dt)) if operating_active else float("nan")
            release_ready = startup_guard_release_ready(metrics, window_config)
            max_age_reached = bool(float(t[k]) >= float(window_config.startup_guard_max_seconds))
            if (not startup_released) and (release_ready or max_age_reached):
                startup_released = True
            metrics["startup_guard_release_ready"] = bool(release_ready)
            metrics["startup_guard_max_age_reached"] = bool(max_age_reached)
            metrics["startup_guard_active"] = bool(window_config.use_startup_guard and not startup_released)
            metrics["startup_guard_released"] = bool(startup_released)
            close_previous_history_event(history, current_score=float(metrics["score"]), config=window_config)
            gains_before = gains.copy()

            hold_problem = ""
            hold_action = ""
            if bool(metrics["startup_guard_active"]):
                hold_problem = "STARTUP_GUARD"
                hold_action = "HOLD_STARTUP_TRANSIENT"
            elif operating_active and float(metrics["operating_transition_age"]) <= float(config.update_seconds):
                hold_problem = "GOOD"
                hold_action = "HOLD_OPERATING_TRANSITION"
            elif (
                not changed
                and float(metrics["avg_error"]) <= 0.08 * max(abs(float(config.setpoint)), 1e-6)
                and float(metrics["overshoot_pct"]) <= 14.0
                and float(metrics["mean_abs_u_ratio"]) <= 0.70
            ):
                hold_problem = "GOOD"
                hold_action = "HOLD_NOMINAL_SETTLING"

            if hold_action:
                metrics["eligible_for_best_score"] = False
                info = {
                    "problem": hold_problem,
                    "action": hold_action,
                    "action_base": hold_action,
                    "raw_delta_kp": 0.0,
                    "raw_delta_ki": 0.0,
                    "raw_delta_kd": 0.0,
                    "delta_kp": 0.0,
                    "delta_ki": 0.0,
                    "delta_kd": 0.0,
                    "rollback": False,
                    "sustained_bias": False,
                    "startup_guard_active": bool(metrics["startup_guard_active"]),
                    "startup_guard_hold_active": bool(metrics["startup_guard_active"]),
                    "setpoint_transition_active": False,
                    "operating_transition_active": bool(operating_active),
                    "ki_setpoint_guard_active": False,
                    "frequency_constraint_active": bool(window_config.use_frequency_prior_constraints),
                    "actuator_guard_active": False,
                    "high_freq_guard_active": False,
                    "ratio_projection_active": False,
                }
                problem_code[k] = float(PROBLEM_TO_CODE.get(hold_problem, PROBLEM_TO_CODE["GOOD"]))
            else:
                eligible_for_best = not metrics["operating_transition_active"]
                metrics["eligible_for_best_score"] = bool(eligible_for_best)
                if eligible_for_best and float(metrics["score"]) < best_score:
                    best_score = float(metrics["score"])
                    best_gains = gains.copy()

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

            history.append(
                {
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
            )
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
        kp=kp,
        ki=ki,
        kd=kd,
        gains=gains,
        disturbance=disturbance,
        thrust=thrust,
        update_flag=update_flag,
        problem_code=problem_code,
        extra={"measurement_noise_std": noise, "mass": mass_hist, "thrust_efficiency": eta_hist, "operating_change_step": switch},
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
    kp: np.ndarray,
    ki: np.ndarray,
    kd: np.ndarray,
    gains: np.ndarray,
    disturbance: np.ndarray,
    thrust: np.ndarray,
    update_flag: np.ndarray,
    problem_code: np.ndarray,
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
        "kp": kp,
        "ki": ki,
        "kd": kd,
        "gains": np.asarray(gains, dtype=np.float32),
        "disturbance": disturbance,
        "thrust": thrust,
        "update_flag": update_flag,
        "problem_code": problem_code,
        "mse": float(np.mean(e**2)),
        "ise": float(np.sum(e**2) * dt),
        "iae": float(np.sum(np.abs(e)) * dt),
        "overshoot": float(np.max(np.maximum(y - r, 0.0))) if len(y) else 0.0,
        "terminal_error": float(e[-1]) if len(e) else 0.0,
        "final_y": float(y[-1]) if len(y) else 0.0,
        "final_u": float(u[-1]) if len(u) else 0.0,
        "final_thrust": float(thrust[-1]) if len(thrust) else 0.0,
        "max_abs_u": float(np.max(np.abs(u))) if len(u) else 0.0,
        "max_abs_y": float(np.max(np.abs(y))) if len(y) else 0.0,
        "num_gain_updates": int(np.sum(update_flag)),
    }
    if extra:
        rollout.update(extra)
    return rollout


def metric_summary(rollout: dict) -> dict:
    out = {
        key: float(rollout[key])
        for key in [
            "mse",
            "ise",
            "iae",
            "overshoot",
            "terminal_error",
            "final_y",
            "final_u",
            "final_thrust",
            "max_abs_u",
            "num_gain_updates",
        ]
        if key in rollout
    }
    out["last10_mean_abs_error"] = float(np.mean(np.abs(np.asarray(rollout["e"])[-500:])))
    out["final_kp"] = float(np.asarray(rollout["kp"])[-1])
    out["final_ki"] = float(np.asarray(rollout["ki"])[-1])
    out["final_kd"] = float(np.asarray(rollout["kd"])[-1])
    return out


def save_candidate_csv(candidate: dict, out_path: Path) -> None:
    fieldnames = [
        "source",
        "kp",
        "ki",
        "kd",
        "objective",
        "coherence",
        "phase_margin_deg",
        "gain_margin",
        "ms",
        "mt",
        "wg",
        "target_wc",
        "control_penalty",
        "step_control_penalty",
    ]
    gains = np.asarray(candidate.get("gains", np.zeros(3)), dtype=float)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "source": candidate.get("source"),
                "kp": float(gains[0]),
                "ki": float(gains[1]),
                "kd": float(gains[2]),
                "objective": candidate.get("objective"),
                "coherence": candidate.get("coherence"),
                "phase_margin_deg": candidate.get("phase_margin_deg"),
                "gain_margin": candidate.get("gain_margin"),
                "ms": candidate.get("ms"),
                "mt": candidate.get("mt"),
                "wg": candidate.get("wg"),
                "target_wc": candidate.get("target_wc"),
                "control_penalty": candidate.get("control_penalty"),
                "step_control_penalty": candidate.get("step_control_penalty"),
            }
        )


def save_plot(
    *,
    identification_rollout: dict,
    rollouts: dict[str, dict],
    config: AltitudeSISOPriorWindowConfig,
    out_path: Path,
) -> None:
    colors = {
        "fixed_prior": "#4D4D4D",
        "plain_window": "#E69F00",
        "freq_window": "#0072B2",
    }
    labels = {
        "fixed_prior": "fixed multi-objective frequency-prior PID",
        "plain_window": "window PID tuner",
        "freq_window": "frequency-constrained window PID tuner",
    }
    first = next(iter(rollouts.values()))
    fig, axes = plt.subplots(5, 1, figsize=(14, 15), sharex=False)
    fig.suptitle("Quadcopter altitude SISO: frequency prior + window tuning", fontsize=14)

    axes[0].plot(identification_rollout["t"], identification_rollout["r"], "k--", linewidth=1.2, label="z_ref")
    axes[0].plot(identification_rollout["t"], identification_rollout["y"], color="#0072B2", linewidth=1.2, label="relay identification z")
    axes[0].plot(identification_rollout["t"], identification_rollout["u"], color="#E69F00", linewidth=0.9, alpha=0.75, label="relay delta thrust")
    axes[0].set_title("Relay identification around hover")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    for key, rollout in rollouts.items():
        axes[1].plot(rollout["t"], rollout["y"], color=colors[key], linewidth=1.4, label=labels[key])
    axes[1].plot(first["t"], first["r"], "k--", linewidth=1.2, label="z_ref")
    switch = operating_change_step(config, int(config.n_steps))
    if switch is not None:
        axes[1].axvline(float(switch) * float(config.dt), color="#777777", linestyle=":", linewidth=1.0, label="mass/efficiency/noise/disturbance change")
    axes[1].set_title("Altitude response")
    axes[1].set_ylabel("z [m]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    for key, rollout in rollouts.items():
        axes[2].plot(rollout["t"], rollout["e"], color=colors[key], linewidth=1.2, label=labels[key])
    axes[2].axhline(0.0, color="#000000", linewidth=0.8)
    axes[2].set_title("Tracking error")
    axes[2].set_ylabel("z_ref - z [m]")
    axes[2].grid(True, alpha=0.3)

    hover = float(config.mass * config.gravity)
    for key, rollout in rollouts.items():
        axes[3].plot(
            rollout["t"],
            np.asarray(rollout["thrust"], dtype=float) - hover,
            color=colors[key],
            linewidth=1.1,
            label=f"{labels[key]} actual delta thrust",
        )
    u_min, u_max = delta_thrust_bounds(config)
    axes[3].axhline(float(u_max), color="#777777", linestyle="--", linewidth=0.8)
    axes[3].axhline(float(u_min), color="#777777", linestyle="--", linewidth=0.8)
    axes[3].set_title("Actual thrust around nominal hover")
    axes[3].set_ylabel("actual thrust - hover [N]")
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
    selected = generate_prior_candidate(ident_result, config)
    prior_gains = np.asarray(selected["gains"], dtype=np.float32)

    rollouts: dict[str, dict] = {}
    histories: dict[str, list[dict]] = {}
    if config.run_fixed_prior:
        rollouts["fixed_prior"] = rollout_fixed_pid(config, prior_gains, seed_offset=3000)
    if config.run_plain_window:
        plain_rollout, plain_history = rollout_window_pid(
            config,
            prior_gains,
            use_frequency_prior_constraints=False,
            seed_offset=3000,
        )
        rollouts["plain_window"] = plain_rollout
        histories["plain_window"] = plain_history
    if config.run_frequency_constrained_window:
        freq_rollout, freq_history = rollout_window_pid(
            config,
            prior_gains,
            use_frequency_prior_constraints=True,
            seed_offset=3000,
        )
        rollouts["freq_window"] = freq_rollout
        histories["freq_window"] = freq_history

    plot_path = out_dir / "quadcopter_altitude_siso_prior_window.png"
    save_plot(
        identification_rollout=ident_rollout,
        rollouts=rollouts,
        config=config,
        out_path=plot_path,
    )
    save_candidate_csv(selected, out_dir / "prior_candidate.csv")
    if "plain_window" in histories:
        write_event_csv(histories["plain_window"], out_dir / "plain_window_events.csv")
    if "freq_window" in histories:
        write_event_csv(histories["freq_window"], out_dir / "freq_constrained_events.csv")

    summary = {
        "method": "hand-written quadcopter altitude SISO with FRF multi-objective prior and window PID tuning",
        "plant": {
            "state": "[z, z_dot, thrust]",
            "dynamics": "T_dot=(T_cmd_delay-T)/tau_m; z_ddot=eta*T/m-g-c_v*z_dot+d",
            "control_input": "delta thrust around nominal hover thrust",
        },
        "config": asdict(config),
        "delta_thrust_bounds": list(delta_thrust_bounds(config)),
        "hover_thrust": float(config.mass * config.gravity),
        "identification": serialize_identification(ident_result),
        "selected_prior_candidate": json_safe(selected),
        "selected_prior_gains": [float(x) for x in prior_gains],
        "metrics": {key: metric_summary(value) for key, value in rollouts.items()},
        "plot_path": str(plot_path),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(json_safe(summary), indent=2), encoding="utf-8")

    print("=== Quadcopter altitude SISO frequency prior + window PID ===")
    print(
        f"FRF identification: ok={ident_result.get('ok')}, "
        f"coherence={none_or_float(ident_result.get('coherence'))}, "
        f"usable_points={ident_result.get('usable_points')}"
    )
    print(
        "Selected prior: "
        f"Kp={prior_gains[0]:.4f}, Ki={prior_gains[1]:.4f}, Kd={prior_gains[2]:.4f}, "
        f"source={selected.get('source')}"
    )
    for key, rollout in rollouts.items():
        metrics = metric_summary(rollout)
        print(
            f"{key}: iae={metrics['iae']:.3f}, last10={metrics['last10_mean_abs_error']:.3f}, "
            f"overshoot={metrics['overshoot']:.3f}, final_gains="
            f"({metrics['final_kp']:.3f}, {metrics['final_ki']:.3f}, {metrics['final_kd']:.3f})"
        )
    print(f"Saved plot: {plot_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
