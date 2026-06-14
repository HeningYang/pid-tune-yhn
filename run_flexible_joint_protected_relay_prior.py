from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from demo_build.frequency_candidates import estimate_plant_frf_iv_fft, generate_frequency_candidates
from flexible_joint_env.dynamics import FlexibleJointDynamicsConfig, FlexibleJointPlant
from run_flexible_joint_free_decay_prior import (
    FlexibleJointFreeDecayConfig,
    analyze_modal_frequency,
    build_prior_constraints,
    run_free_response,
)


@dataclass
class FlexibleJointProtectedRelayConfig:
    dt: float = 0.001
    horizon_seconds: float = 16.0
    seed: int = 0
    reference: float = 0.0

    safety_kp: float = 0.03
    u_min: float = -2.0
    u_max: float = 2.0

    relay_amplitude: float = 0.012
    relay_hysteresis: float = 0.0015
    relay_filter_tau: float = 0.05
    relay_start_time: float = 0.5
    relay_stop_time: float | None = None

    initial_theta_l: float = 0.0
    initial_theta_l_dot: float = 0.0
    initial_theta_m: float = 0.0
    initial_theta_m_dot: float = 0.0

    I_scale: float = 1.0
    J_scale: float = 1.0
    k_scale: float = 1.0
    m0gl_scale: float = 1.0
    process_noise_std: float = 0.0
    measurement_noise_std: float = 0.0

    max_abs_theta_l: float = 0.20
    max_abs_flex_deflection: float = 0.05
    saturation_guard_fraction: float = 0.90

    modal_horizon_seconds: float = 10.0
    modal_initial_theta_l: float = 0.05
    modal_flex_mode_min_hz: float = 2.0

    frf_nperseg: int = 4096
    frf_w_min: float = 1.0
    frf_w_max: float = 18.0
    coherence_threshold: float = 0.25
    usable_points_min: int = 3
    max_selected_points: int = 12

    candidates_per_style: int = 2
    kp_range: tuple[float, float] = (0.0, 5.0)
    ki_range: tuple[float, float] = (0.0, 0.5)
    kd_range: tuple[float, float] = (0.0, 0.2)
    pid_filter_n: float = 20.0
    use_margin_constraints: bool = True
    phase_margin_deg: float = 70.0
    gain_margin: float = 4.0
    margin_weight: float = 1.5
    kd_target: float = 0.005
    kd_weight: float = 0.5
    ki_kp_ratio_target: float = 0.0
    ki_kp_ratio_weight: float = 0.2
    use_low_frequency_loop_gain_constraint: bool = True
    low_frequency_w_max: float = 3.5
    low_frequency_min_coherence: float = 0.20
    low_frequency_loop_gain_target: float = 2.4
    low_frequency_penalty_weight: float = 2.5
    low_frequency_integral_loop_gain_target: float = 1.4
    low_frequency_integral_penalty_weight: float = 2.0
    low_frequency_boost_enabled: bool = True
    low_frequency_boost_grid_size: int = 41
    low_frequency_boost_change_weight: float = 0.02
    use_flex_response_penalty: bool = True
    flex_penalty_weight: float = 300.0
    enable_modal_safety_clip: bool = False
    output_kp_max: float = 0.18
    output_ki_max: float = 0.02
    output_kd_max: float = 0.01

    out_dir: str = "artifacts/flexible_joint_protected_relay_prior"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Protected relay frequency-prior identification for the flexible-joint system. "
            "A low-bandwidth P-only safety stabilizer keeps the plant inside a safe region; "
            "a small filtered relay probe provides frequency information for FRF/coherence "
            "estimation and PID prior fitting."
        )
    )
    parser.add_argument("--out-dir", type=str, default=FlexibleJointProtectedRelayConfig.out_dir)
    parser.add_argument("--dt", type=float, default=FlexibleJointProtectedRelayConfig.dt)
    parser.add_argument("--horizon-seconds", type=float, default=FlexibleJointProtectedRelayConfig.horizon_seconds)
    parser.add_argument("--seed", type=int, default=FlexibleJointProtectedRelayConfig.seed)
    parser.add_argument("--reference", type=float, default=FlexibleJointProtectedRelayConfig.reference)
    parser.add_argument("--safety-kp", type=float, default=FlexibleJointProtectedRelayConfig.safety_kp)
    parser.add_argument("--u-min", type=float, default=FlexibleJointProtectedRelayConfig.u_min)
    parser.add_argument("--u-max", type=float, default=FlexibleJointProtectedRelayConfig.u_max)
    parser.add_argument("--relay-amplitude", type=float, default=FlexibleJointProtectedRelayConfig.relay_amplitude)
    parser.add_argument("--relay-hysteresis", type=float, default=FlexibleJointProtectedRelayConfig.relay_hysteresis)
    parser.add_argument("--relay-filter-tau", type=float, default=FlexibleJointProtectedRelayConfig.relay_filter_tau)
    parser.add_argument("--relay-start-time", type=float, default=FlexibleJointProtectedRelayConfig.relay_start_time)
    parser.add_argument("--relay-stop-time", type=float, default=None)
    parser.add_argument("--initial-theta-l", type=float, default=FlexibleJointProtectedRelayConfig.initial_theta_l)
    parser.add_argument("--initial-theta-l-dot", type=float, default=FlexibleJointProtectedRelayConfig.initial_theta_l_dot)
    parser.add_argument("--initial-theta-m", type=float, default=FlexibleJointProtectedRelayConfig.initial_theta_m)
    parser.add_argument("--initial-theta-m-dot", type=float, default=FlexibleJointProtectedRelayConfig.initial_theta_m_dot)
    parser.add_argument("--I-scale", type=float, default=FlexibleJointProtectedRelayConfig.I_scale)
    parser.add_argument("--J-scale", type=float, default=FlexibleJointProtectedRelayConfig.J_scale)
    parser.add_argument("--k-scale", type=float, default=FlexibleJointProtectedRelayConfig.k_scale)
    parser.add_argument("--m0gl-scale", type=float, default=FlexibleJointProtectedRelayConfig.m0gl_scale)
    parser.add_argument("--process-noise-std", type=float, default=FlexibleJointProtectedRelayConfig.process_noise_std)
    parser.add_argument("--measurement-noise-std", type=float, default=FlexibleJointProtectedRelayConfig.measurement_noise_std)
    parser.add_argument("--max-abs-theta-l", type=float, default=FlexibleJointProtectedRelayConfig.max_abs_theta_l)
    parser.add_argument("--max-abs-flex-deflection", type=float, default=FlexibleJointProtectedRelayConfig.max_abs_flex_deflection)
    parser.add_argument("--saturation-guard-fraction", type=float, default=FlexibleJointProtectedRelayConfig.saturation_guard_fraction)
    parser.add_argument("--modal-horizon-seconds", type=float, default=FlexibleJointProtectedRelayConfig.modal_horizon_seconds)
    parser.add_argument("--modal-initial-theta-l", type=float, default=FlexibleJointProtectedRelayConfig.modal_initial_theta_l)
    parser.add_argument("--modal-flex-mode-min-hz", type=float, default=FlexibleJointProtectedRelayConfig.modal_flex_mode_min_hz)
    parser.add_argument("--frf-nperseg", type=int, default=FlexibleJointProtectedRelayConfig.frf_nperseg)
    parser.add_argument("--frf-w-min", type=float, default=FlexibleJointProtectedRelayConfig.frf_w_min)
    parser.add_argument("--frf-w-max", type=float, default=FlexibleJointProtectedRelayConfig.frf_w_max)
    parser.add_argument("--coherence-threshold", type=float, default=FlexibleJointProtectedRelayConfig.coherence_threshold)
    parser.add_argument("--usable-points-min", type=int, default=FlexibleJointProtectedRelayConfig.usable_points_min)
    parser.add_argument("--max-selected-points", type=int, default=FlexibleJointProtectedRelayConfig.max_selected_points)
    parser.add_argument("--candidates-per-style", type=int, default=FlexibleJointProtectedRelayConfig.candidates_per_style)
    parser.add_argument("--kp-max", type=float, default=FlexibleJointProtectedRelayConfig.kp_range[1])
    parser.add_argument("--ki-max", type=float, default=FlexibleJointProtectedRelayConfig.ki_range[1])
    parser.add_argument("--kd-max", type=float, default=FlexibleJointProtectedRelayConfig.kd_range[1])
    parser.add_argument("--pid-filter-n", type=float, default=FlexibleJointProtectedRelayConfig.pid_filter_n)
    parser.add_argument("--no-margin-constraints", action="store_true")
    parser.add_argument("--phase-margin-deg", type=float, default=FlexibleJointProtectedRelayConfig.phase_margin_deg)
    parser.add_argument("--gain-margin", type=float, default=FlexibleJointProtectedRelayConfig.gain_margin)
    parser.add_argument("--margin-weight", type=float, default=FlexibleJointProtectedRelayConfig.margin_weight)
    parser.add_argument("--kd-target", type=float, default=FlexibleJointProtectedRelayConfig.kd_target)
    parser.add_argument("--kd-weight", type=float, default=FlexibleJointProtectedRelayConfig.kd_weight)
    parser.add_argument("--ki-kp-ratio-target", type=float, default=FlexibleJointProtectedRelayConfig.ki_kp_ratio_target)
    parser.add_argument("--ki-kp-ratio-weight", type=float, default=FlexibleJointProtectedRelayConfig.ki_kp_ratio_weight)
    parser.add_argument("--no-low-frequency-loop-gain-constraint", action="store_true")
    parser.add_argument("--low-frequency-w-max", type=float, default=FlexibleJointProtectedRelayConfig.low_frequency_w_max)
    parser.add_argument("--low-frequency-min-coherence", type=float, default=FlexibleJointProtectedRelayConfig.low_frequency_min_coherence)
    parser.add_argument("--low-frequency-loop-gain-target", type=float, default=FlexibleJointProtectedRelayConfig.low_frequency_loop_gain_target)
    parser.add_argument("--low-frequency-penalty-weight", type=float, default=FlexibleJointProtectedRelayConfig.low_frequency_penalty_weight)
    parser.add_argument("--low-frequency-integral-loop-gain-target", type=float, default=FlexibleJointProtectedRelayConfig.low_frequency_integral_loop_gain_target)
    parser.add_argument("--low-frequency-integral-penalty-weight", type=float, default=FlexibleJointProtectedRelayConfig.low_frequency_integral_penalty_weight)
    parser.add_argument("--disable-low-frequency-boost", action="store_true")
    parser.add_argument("--low-frequency-boost-grid-size", type=int, default=FlexibleJointProtectedRelayConfig.low_frequency_boost_grid_size)
    parser.add_argument("--low-frequency-boost-change-weight", type=float, default=FlexibleJointProtectedRelayConfig.low_frequency_boost_change_weight)
    parser.add_argument("--no-flex-response-penalty", action="store_true")
    parser.add_argument("--flex-penalty-weight", type=float, default=FlexibleJointProtectedRelayConfig.flex_penalty_weight)
    parser.add_argument("--enable-modal-safety-clip", action="store_true")
    parser.add_argument("--disable-modal-safety-clip", action="store_true")
    parser.add_argument("--output-kp-max", type=float, default=FlexibleJointProtectedRelayConfig.output_kp_max)
    parser.add_argument("--output-ki-max", type=float, default=FlexibleJointProtectedRelayConfig.output_ki_max)
    parser.add_argument("--output-kd-max", type=float, default=FlexibleJointProtectedRelayConfig.output_kd_max)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> FlexibleJointProtectedRelayConfig:
    return FlexibleJointProtectedRelayConfig(
        dt=float(args.dt),
        horizon_seconds=float(args.horizon_seconds),
        seed=int(args.seed),
        reference=float(args.reference),
        safety_kp=float(args.safety_kp),
        u_min=float(args.u_min),
        u_max=float(args.u_max),
        relay_amplitude=float(args.relay_amplitude),
        relay_hysteresis=float(args.relay_hysteresis),
        relay_filter_tau=float(args.relay_filter_tau),
        relay_start_time=float(args.relay_start_time),
        relay_stop_time=None if args.relay_stop_time is None else float(args.relay_stop_time),
        initial_theta_l=float(args.initial_theta_l),
        initial_theta_l_dot=float(args.initial_theta_l_dot),
        initial_theta_m=float(args.initial_theta_m),
        initial_theta_m_dot=float(args.initial_theta_m_dot),
        I_scale=float(args.I_scale),
        J_scale=float(args.J_scale),
        k_scale=float(args.k_scale),
        m0gl_scale=float(args.m0gl_scale),
        process_noise_std=float(args.process_noise_std),
        measurement_noise_std=float(args.measurement_noise_std),
        max_abs_theta_l=float(args.max_abs_theta_l),
        max_abs_flex_deflection=float(args.max_abs_flex_deflection),
        saturation_guard_fraction=float(args.saturation_guard_fraction),
        modal_horizon_seconds=float(args.modal_horizon_seconds),
        modal_initial_theta_l=float(args.modal_initial_theta_l),
        modal_flex_mode_min_hz=float(args.modal_flex_mode_min_hz),
        frf_nperseg=int(args.frf_nperseg),
        frf_w_min=float(args.frf_w_min),
        frf_w_max=float(args.frf_w_max),
        coherence_threshold=float(args.coherence_threshold),
        usable_points_min=int(args.usable_points_min),
        max_selected_points=int(args.max_selected_points),
        candidates_per_style=int(args.candidates_per_style),
        kp_range=(0.0, float(args.kp_max)),
        ki_range=(0.0, float(args.ki_max)),
        kd_range=(0.0, float(args.kd_max)),
        pid_filter_n=float(args.pid_filter_n),
        use_margin_constraints=not bool(args.no_margin_constraints),
        phase_margin_deg=float(args.phase_margin_deg),
        gain_margin=float(args.gain_margin),
        margin_weight=float(args.margin_weight),
        kd_target=float(args.kd_target),
        kd_weight=float(args.kd_weight),
        ki_kp_ratio_target=float(args.ki_kp_ratio_target),
        ki_kp_ratio_weight=float(args.ki_kp_ratio_weight),
        use_low_frequency_loop_gain_constraint=not bool(args.no_low_frequency_loop_gain_constraint),
        low_frequency_w_max=float(args.low_frequency_w_max),
        low_frequency_min_coherence=float(args.low_frequency_min_coherence),
        low_frequency_loop_gain_target=float(args.low_frequency_loop_gain_target),
        low_frequency_penalty_weight=float(args.low_frequency_penalty_weight),
        low_frequency_integral_loop_gain_target=float(args.low_frequency_integral_loop_gain_target),
        low_frequency_integral_penalty_weight=float(args.low_frequency_integral_penalty_weight),
        low_frequency_boost_enabled=not bool(args.disable_low_frequency_boost),
        low_frequency_boost_grid_size=int(args.low_frequency_boost_grid_size),
        low_frequency_boost_change_weight=float(args.low_frequency_boost_change_weight),
        use_flex_response_penalty=not bool(args.no_flex_response_penalty),
        flex_penalty_weight=float(args.flex_penalty_weight),
        enable_modal_safety_clip=bool(args.enable_modal_safety_clip) and not bool(args.disable_modal_safety_clip),
        output_kp_max=float(args.output_kp_max),
        output_ki_max=float(args.output_ki_max),
        output_kd_max=float(args.output_kd_max),
        out_dir=str(args.out_dir),
    )


def estimate_modal_constraints(config: FlexibleJointProtectedRelayConfig) -> dict:
    modal_config = FlexibleJointFreeDecayConfig(
        dt=config.dt,
        horizon_seconds=config.modal_horizon_seconds,
        seed=config.seed,
        initial_theta_l=config.modal_initial_theta_l,
        initial_theta_l_dot=0.0,
        initial_theta_m=0.0,
        initial_theta_m_dot=0.0,
        I_scale=config.I_scale,
        J_scale=config.J_scale,
        k_scale=config.k_scale,
        m0gl_scale=config.m0gl_scale,
        process_noise_std=0.0,
        measurement_noise_std=config.measurement_noise_std,
        flex_mode_min_hz=config.modal_flex_mode_min_hz,
    )
    rollout = run_free_response(modal_config)
    load_analysis = analyze_modal_frequency(rollout["theta_l_measured"], modal_config)
    flex_analysis = analyze_modal_frequency(rollout["flex_measured"], modal_config)
    constraints = build_prior_constraints(load_analysis, flex_analysis, modal_config)
    return {
        "load_angle_frequency_analysis": compact_modal_analysis(load_analysis),
        "elastic_deflection_frequency_analysis": compact_modal_analysis(flex_analysis),
        "frequency_prior_constraints": constraints,
    }


def compact_modal_analysis(analysis: dict) -> dict:
    return {
        "dominant_frequency_hz": analysis["dominant_frequency_hz"],
        "dominant_frequency_rad_s": analysis["dominant_frequency_rad_s"],
        "peaks": analysis["peaks"],
    }


def run_protected_relay_identification(config: FlexibleJointProtectedRelayConfig) -> dict:
    rng = np.random.default_rng(config.seed)
    plant = FlexibleJointPlant(
        FlexibleJointDynamicsConfig(
            dt=config.dt,
            I_scale=config.I_scale,
            J_scale=config.J_scale,
            k_scale=config.k_scale,
            m0gl_scale=config.m0gl_scale,
            disturbance_type="none",
            process_noise_std=config.process_noise_std,
        )
    )
    initial_state = np.array(
        [
            config.initial_theta_l,
            config.initial_theta_l_dot,
            config.initial_theta_m,
            config.initial_theta_m_dot,
        ],
        dtype=float,
    )
    state = plant.reset(initial_state, seed=config.seed)

    n_steps = int(round(config.horizon_seconds / config.dt))
    t = np.arange(n_steps, dtype=float) * config.dt

    state_hist = np.zeros((n_steps, 4), dtype=float)
    theta_l_measured = np.zeros(n_steps, dtype=float)
    error_hist = np.zeros(n_steps, dtype=float)
    u_safe_hist = np.zeros(n_steps, dtype=float)
    u_probe_hist = np.zeros(n_steps, dtype=float)
    u_raw_relay_hist = np.zeros(n_steps, dtype=float)
    relay_state_hist = np.zeros(n_steps, dtype=float)
    u_total_hist = np.zeros(n_steps, dtype=float)
    saturated_hist = np.zeros(n_steps, dtype=bool)
    relay_enabled_hist = np.zeros(n_steps, dtype=bool)

    relay_state = 1.0
    u_probe = 0.0
    abort_reason: str | None = None
    alpha = relay_filter_alpha(config.dt, config.relay_filter_tau)
    relay_stop_time = config.horizon_seconds if config.relay_stop_time is None else config.relay_stop_time

    for idx, current_t in enumerate(t):
        measured_theta_l = float(state[0] + rng.normal(0.0, config.measurement_noise_std))
        error = float(config.reference - measured_theta_l)

        if current_t >= config.relay_start_time and current_t <= relay_stop_time and abort_reason is None:
            if relay_state > 0.0 and error < -config.relay_hysteresis:
                relay_state = -1.0
            elif relay_state < 0.0 and error > config.relay_hysteresis:
                relay_state = 1.0
            relay_target = float(config.relay_amplitude * relay_state)
            relay_enabled = True
        else:
            relay_target = 0.0
            relay_enabled = False

        u_probe = float(u_probe + alpha * (relay_target - u_probe))
        u_safe = float(config.safety_kp * error)
        u_unsat = float(u_safe + u_probe)
        u_total = float(np.clip(u_unsat, config.u_min, config.u_max))
        saturated = bool(abs(u_total - u_unsat) > 1e-12)

        if abort_reason is None:
            flex = float(state[0] - state[2])
            guard_limit = config.saturation_guard_fraction * max(abs(config.u_min), abs(config.u_max))
            if abs(float(state[0])) > config.max_abs_theta_l:
                abort_reason = "theta_l_guard"
            elif abs(flex) > config.max_abs_flex_deflection:
                abort_reason = "flex_deflection_guard"
            elif abs(u_unsat) > guard_limit:
                abort_reason = "control_guard"
            if abort_reason is not None:
                u_probe = 0.0
                relay_target = 0.0
                u_unsat = float(u_safe)
                u_total = float(np.clip(u_unsat, config.u_min, config.u_max))
                saturated = bool(abs(u_total - u_unsat) > 1e-12)
                relay_enabled = False

        state_hist[idx] = state
        theta_l_measured[idx] = measured_theta_l
        error_hist[idx] = error
        u_safe_hist[idx] = u_safe
        u_probe_hist[idx] = u_probe
        u_raw_relay_hist[idx] = relay_target
        relay_state_hist[idx] = relay_state
        u_total_hist[idx] = u_total
        saturated_hist[idx] = saturated
        relay_enabled_hist[idx] = relay_enabled

        state = plant.step(u_total)

    return {
        "t": t,
        "state": state_hist,
        "theta_l": state_hist[:, 0],
        "theta_l_dot": state_hist[:, 1],
        "theta_m": state_hist[:, 2],
        "theta_m_dot": state_hist[:, 3],
        "theta_l_measured": theta_l_measured,
        "flex_deflection": state_hist[:, 0] - state_hist[:, 2],
        "error": error_hist,
        "u_safe": u_safe_hist,
        "u_probe": u_probe_hist,
        "u_raw_relay": u_raw_relay_hist,
        "relay_state": relay_state_hist,
        "u": u_total_hist,
        "saturated": saturated_hist,
        "relay_enabled": relay_enabled_hist,
        "abort_reason": abort_reason,
    }


def relay_filter_alpha(dt: float, tau: float) -> float:
    tau = max(float(tau), 0.0)
    if tau <= 0.0:
        return 1.0
    return float(dt / (tau + dt))


def estimate_relay_frf(rollout: dict, config: FlexibleJointProtectedRelayConfig, modal_constraints: dict) -> dict:
    enabled = np.asarray(rollout["relay_enabled"], dtype=bool)
    if np.sum(enabled) < config.frf_nperseg:
        # Keep the full signal as a fallback, but the result will likely fail
        # the usable-point/coherence checks.
        analysis_mask = np.ones_like(enabled, dtype=bool)
    else:
        first = int(np.argmax(enabled))
        last_enabled = int(np.where(enabled)[0][-1]) + 1
        analysis_mask = np.zeros_like(enabled, dtype=bool)
        analysis_mask[first:last_enabled] = True

    u_probe = np.asarray(rollout["u_probe"][analysis_mask], dtype=float)
    u_plant = np.asarray(rollout["u"][analysis_mask], dtype=float)
    y = np.asarray(rollout["theta_l_measured"][analysis_mask], dtype=float)
    flex_y = np.asarray(rollout["flex_deflection"][analysis_mask], dtype=float)

    w_full, P_full, coherence_full = estimate_plant_frf_iv_fft(
        u_plant=u_plant,
        y=y,
        u_probe=u_probe,
        dt=config.dt,
        nperseg=config.frf_nperseg,
    )
    w_flex_full, P_flex_full, coherence_flex_full = estimate_plant_frf_iv_fft(
        u_plant=u_plant,
        y=flex_y,
        u_probe=u_probe,
        dt=config.dt,
        nperseg=config.frf_nperseg,
    )
    valid = np.isfinite(w_full) & np.isfinite(np.real(P_full)) & np.isfinite(np.imag(P_full)) & np.isfinite(coherence_full) & (w_full > 0.0)
    w_full = np.asarray(w_full[valid], dtype=float)
    P_full = np.asarray(P_full[valid], dtype=complex)
    coherence_full = np.asarray(coherence_full[valid], dtype=float)

    valid_flex = (
        np.isfinite(w_flex_full)
        & np.isfinite(np.real(P_flex_full))
        & np.isfinite(np.imag(P_flex_full))
        & np.isfinite(coherence_flex_full)
        & (w_flex_full > 0.0)
    )
    w_flex_full = np.asarray(w_flex_full[valid_flex], dtype=float)
    P_flex_full = np.asarray(P_flex_full[valid_flex], dtype=complex)
    coherence_flex_full = np.asarray(coherence_flex_full[valid_flex], dtype=float)
    P_flex_on_y_grid = interp_complex_curve(w_flex_full, P_flex_full, w_full)
    coherence_flex_on_y_grid = np.interp(w_full, w_flex_full, coherence_flex_full) if len(w_flex_full) else np.zeros_like(w_full)

    flex_mode = modal_constraints.get("frequency_prior_constraints", {}).get("flex_mode")
    flex_w = None if flex_mode is None else float(flex_mode["frequency_rad_s"])
    w_max = float(config.frf_w_max)
    if flex_w is not None and np.isfinite(flex_w) and flex_w > 0.0:
        w_max = min(w_max, 0.25 * flex_w)

    band = (w_full >= float(config.frf_w_min)) & (w_full <= w_max)
    avoid = np.zeros_like(band, dtype=bool)
    if flex_w is not None and np.isfinite(flex_w) and flex_w > 0.0:
        avoid = (w_full >= 0.75 * flex_w) & (w_full <= 1.25 * flex_w)
    candidate_mask = band & (~avoid)

    selected_mask = candidate_mask & (coherence_full >= float(config.coherence_threshold))
    if int(np.sum(selected_mask)) < int(config.usable_points_min):
        candidate_indices = np.where(candidate_mask)[0]
        ordered = sorted(candidate_indices, key=lambda i: float(coherence_full[i]), reverse=True)
        chosen = ordered[: max(int(config.usable_points_min), min(len(ordered), int(config.max_selected_points)))]
        selected_mask = np.zeros_like(candidate_mask, dtype=bool)
        selected_mask[chosen] = True

    selected_indices = np.where(selected_mask)[0]
    if len(selected_indices) > int(config.max_selected_points):
        ordered = sorted(selected_indices, key=lambda i: float(coherence_full[i]), reverse=True)
        keep = sorted(ordered[: int(config.max_selected_points)])
        selected_mask = np.zeros_like(candidate_mask, dtype=bool)
        selected_mask[keep] = True

    selected_w = np.asarray(w_full[selected_mask], dtype=float)
    selected_P = np.asarray(P_full[selected_mask], dtype=complex)
    selected_coherence = np.asarray(coherence_full[selected_mask], dtype=float)
    selected_P_flex = np.asarray(P_flex_on_y_grid[selected_mask], dtype=complex)
    selected_flex_coherence = np.asarray(coherence_flex_on_y_grid[selected_mask], dtype=float)

    mean_coherence = float(np.mean(selected_coherence)) if len(selected_coherence) else 0.0
    mean_flex_coherence = float(np.mean(selected_flex_coherence)) if len(selected_flex_coherence) else 0.0
    ok = bool(len(selected_w) >= config.usable_points_min and mean_coherence >= 0.10)
    return {
        "ok": ok,
        "reason": None if ok else "low_coherence_or_too_few_points",
        "coherence": mean_coherence,
        "usable_points": int(len(selected_w)),
        "high_coherence_points": int(np.sum(selected_coherence >= float(config.coherence_threshold))),
        "w": selected_w,
        "P_hat": selected_P,
        "coherence_curve": selected_coherence,
        "P_flex_hat": selected_P_flex,
        "flex_coherence_curve": selected_flex_coherence,
        "w_full": w_full,
        "P_hat_full": P_full,
        "coherence_full": coherence_full,
        "w_flex_full": w_flex_full,
        "P_flex_hat_full": P_flex_full,
        "flex_coherence_full": coherence_flex_full,
        "P_flex_hat_on_selected_grid": selected_P_flex,
        "flex_coherence": mean_flex_coherence,
        "selected_w_max": float(w_max),
        "analysis_samples": int(len(y)),
    }


def interp_complex_curve(source_w: np.ndarray, source_values: np.ndarray, target_w: np.ndarray) -> np.ndarray:
    source_w = np.asarray(source_w, dtype=float)
    source_values = np.asarray(source_values, dtype=complex)
    target_w = np.asarray(target_w, dtype=float)
    if len(source_w) == 0 or len(source_values) == 0 or len(target_w) == 0:
        return np.zeros_like(target_w, dtype=complex)
    order = np.argsort(source_w)
    sorted_w = source_w[order]
    sorted_values = source_values[order]
    real_part = np.interp(target_w, sorted_w, np.real(sorted_values))
    imag_part = np.interp(target_w, sorted_w, np.imag(sorted_values))
    return real_part + 1j * imag_part


def build_margin_design(config: FlexibleJointProtectedRelayConfig) -> dict | None:
    if not config.use_margin_constraints:
        return None
    design: dict[str, float | bool] = {
        "enabled": True,
        "phase_margin_deg": float(config.phase_margin_deg),
        "gain_margin": float(config.gain_margin),
        "margin_weight": float(config.margin_weight),
        "kd_target": float(config.kd_target),
        "kd_weight": float(config.kd_weight),
        "ki_kp_ratio_target": float(config.ki_kp_ratio_target),
        "ki_kp_ratio_weight": float(config.ki_kp_ratio_weight),
    }
    return design


def generate_pid_prior_candidates(identification_result: dict, config: FlexibleJointProtectedRelayConfig) -> list[dict]:
    su_templates = (
        ("conservative", 0.16, 3.0),
        ("conservative", 0.18, 2.5),
        ("conservative", 0.20, 2.0),
        ("balanced", 0.20, 2.0),
        ("balanced", 0.22, 1.6),
        ("balanced", 0.24, 1.3),
    )
    candidates = generate_frequency_candidates(
        identification_result,
        baseline_gains=np.asarray([config.safety_kp, 0.0, 0.0], dtype=np.float32),
        rng=np.random.default_rng(config.seed),
        candidates_per_style=config.candidates_per_style,
        kp_range=config.kp_range,
        ki_range=config.ki_range,
        kd_range=config.kd_range,
        pid_filter_n=config.pid_filter_n,
        margin_design=build_margin_design(config),
        su_templates=su_templates,
    )
    candidates = apply_low_frequency_open_loop_constraint(candidates, identification_result, config)
    candidates = apply_modal_safety_clip(candidates, config)
    candidates = apply_flex_response_penalty(candidates, identification_result, config)
    return sorted(candidates, key=lambda item: float(item.get("score", item.get("fit_residual", 1e9))))


def apply_low_frequency_open_loop_constraint(
    candidates: list[dict],
    identification_result: dict,
    config: FlexibleJointProtectedRelayConfig,
) -> list[dict]:
    if not bool(config.use_low_frequency_loop_gain_constraint):
        return candidates

    low_data = select_low_frequency_frf_points(identification_result, config)
    w = low_data["w"]
    P_theta = low_data["P_hat"]
    coherence = low_data["coherence"]
    if len(w) == 0 or len(P_theta) != len(w):
        return candidates

    target = max(float(config.low_frequency_loop_gain_target), 1e-6)
    integral_target = max(float(config.low_frequency_integral_loop_gain_target), 0.0)
    weights = np.clip(np.asarray(coherence, dtype=float), 1e-3, 1.0)
    weights = weights / max(float(np.sum(weights)), 1e-12)

    constrained: list[dict] = []
    for item in candidates:
        scored_item = score_low_frequency_open_loop_candidate(
            item,
            w=w,
            P_theta=P_theta,
            weights=weights,
            target=target,
            integral_target=integral_target,
            config=config,
        )
        constrained.append(scored_item)

        if not bool(config.low_frequency_boost_enabled):
            continue
        boosted = build_low_frequency_boosted_candidate(
            scored_item,
            w=w,
            P_theta=P_theta,
            weights=weights,
            target=target,
            integral_target=integral_target,
            config=config,
        )
        if boosted is not None:
            constrained.append(boosted)

    return constrained


def select_low_frequency_frf_points(
    identification_result: dict,
    config: FlexibleJointProtectedRelayConfig,
) -> dict[str, np.ndarray]:
    full_w = np.asarray(identification_result.get("w_full", np.array([])), dtype=float)
    full_P = np.asarray(identification_result.get("P_hat_full", np.array([])), dtype=complex)
    full_coh = np.asarray(identification_result.get("coherence_full", np.array([])), dtype=float)

    if len(full_w) == 0 or len(full_P) != len(full_w) or len(full_coh) != len(full_w):
        full_w = np.asarray(identification_result.get("w", np.array([])), dtype=float)
        full_P = np.asarray(identification_result.get("P_hat", np.array([])), dtype=complex)
        full_coh = np.asarray(identification_result.get("coherence_curve", np.array([])), dtype=float)

    valid = (
        np.isfinite(full_w)
        & (full_w > 0.0)
        & np.isfinite(np.real(full_P))
        & np.isfinite(np.imag(full_P))
        & np.isfinite(full_coh)
    )
    w = np.asarray(full_w[valid], dtype=float)
    P = np.asarray(full_P[valid], dtype=complex)
    coherence = np.asarray(full_coh[valid], dtype=float)
    if len(w) == 0:
        return {"w": np.array([], dtype=float), "P_hat": np.array([], dtype=complex), "coherence": np.array([], dtype=float)}

    order = np.argsort(w)
    w = w[order]
    P = P[order]
    coherence = coherence[order]

    low_band = w <= float(config.low_frequency_w_max)
    reliable = coherence >= float(config.low_frequency_min_coherence)
    mask = low_band & reliable
    if not np.any(mask):
        mask = low_band
    if not np.any(mask):
        keep = np.arange(min(3, len(w)))
    else:
        keep = np.where(mask)[0]

    return {
        "w": np.asarray(w[keep], dtype=float),
        "P_hat": np.asarray(P[keep], dtype=complex),
        "coherence": np.asarray(coherence[keep], dtype=float),
    }


def score_low_frequency_open_loop_candidate(
    item: dict,
    *,
    w: np.ndarray,
    P_theta: np.ndarray,
    weights: np.ndarray,
    target: float,
    integral_target: float,
    config: FlexibleJointProtectedRelayConfig,
) -> dict:
    new_item = dict(item)
    gains = np.asarray(new_item.get("gains", np.zeros(3)), dtype=float)
    if gains.shape != (3,):
        return new_item

    C = pid_freq_response(gains[0], gains[1], gains[2], w, N=config.pid_filter_n)
    loop_gain = np.abs(C * P_theta)
    deficit = np.maximum(0.0, target - loop_gain) / target
    deficit_index = float(np.sum(weights * deficit**2))
    penalty = float(config.low_frequency_penalty_weight) * deficit_index
    integral_loop_gain = np.abs((float(gains[1]) / (1j * w + 1e-12)) * P_theta)
    if integral_target > 0.0:
        integral_deficit = np.maximum(0.0, integral_target - integral_loop_gain) / integral_target
        integral_deficit_index = float(np.sum(weights * integral_deficit**2))
        integral_penalty = float(config.low_frequency_integral_penalty_weight) * integral_deficit_index
    else:
        integral_deficit_index = 0.0
        integral_penalty = 0.0
    old_score = float(new_item.get("score", new_item.get("total_fit_residual", new_item.get("fit_residual", 0.0)) or 0.0))

    new_item["pre_low_frequency_penalty_score"] = old_score
    new_item["low_frequency_w_rad_s"] = np.asarray(w, dtype=float)
    new_item["low_frequency_open_loop_gain"] = np.asarray(loop_gain, dtype=float)
    new_item["low_frequency_integral_open_loop_gain"] = np.asarray(integral_loop_gain, dtype=float)
    new_item["low_frequency_open_loop_gain_min"] = float(np.min(loop_gain)) if len(loop_gain) else None
    new_item["low_frequency_open_loop_gain_mean"] = float(np.sum(weights * loop_gain)) if len(loop_gain) else None
    new_item["low_frequency_integral_open_loop_gain_min"] = float(np.min(integral_loop_gain)) if len(integral_loop_gain) else None
    new_item["low_frequency_integral_open_loop_gain_mean"] = (
        float(np.sum(weights * integral_loop_gain)) if len(integral_loop_gain) else None
    )
    new_item["low_frequency_loop_gain_target"] = target
    new_item["low_frequency_integral_loop_gain_target"] = integral_target
    new_item["low_frequency_deficit_index"] = deficit_index
    new_item["low_frequency_integral_deficit_index"] = integral_deficit_index
    new_item["low_frequency_penalty"] = penalty
    new_item["low_frequency_integral_penalty"] = integral_penalty
    new_item["score"] = float(old_score + penalty + integral_penalty)
    return new_item


def build_low_frequency_boosted_candidate(
    item: dict,
    *,
    w: np.ndarray,
    P_theta: np.ndarray,
    weights: np.ndarray,
    target: float,
    integral_target: float,
    config: FlexibleJointProtectedRelayConfig,
) -> dict | None:
    gains = np.asarray(item.get("gains", np.zeros(3)), dtype=float)
    if gains.shape != (3,):
        return None

    kp0, ki0, kd0 = (float(gains[0]), float(gains[1]), float(gains[2]))
    kp_max = float(config.kp_range[1])
    ki_max = float(config.ki_range[1])
    grid_size = max(5, int(config.low_frequency_boost_grid_size))
    kp_grid = np.linspace(kp0, kp_max, grid_size)
    ki_grid = np.linspace(ki0, ki_max, grid_size)

    best: tuple[float, float, float, float] | None = None
    for kp in kp_grid:
        for ki in ki_grid:
            candidate_gains = np.asarray([kp, ki, kd0], dtype=float)
            C = pid_freq_response(kp, ki, kd0, w, N=config.pid_filter_n)
            loop_gain = np.abs(C * P_theta)
            deficit = np.maximum(0.0, target - loop_gain) / target
            deficit_index = float(np.sum(weights * deficit**2))
            integral_loop_gain = np.abs((ki / (1j * w + 1e-12)) * P_theta)
            if integral_target > 0.0:
                integral_deficit = np.maximum(0.0, integral_target - integral_loop_gain) / integral_target
                integral_deficit_index = float(np.sum(weights * integral_deficit**2))
            else:
                integral_deficit_index = 0.0
            normalized_kp_step = 0.0 if kp_max <= kp0 else (kp - kp0) / max(kp_max - kp0, 1e-12)
            normalized_ki_step = 0.0 if ki_max <= ki0 else (ki - ki0) / max(ki_max - ki0, 1e-12)
            change_index = float(normalized_kp_step**2 + normalized_ki_step**2)
            objective = (
                float(config.low_frequency_penalty_weight) * deficit_index
                + float(config.low_frequency_integral_penalty_weight) * integral_deficit_index
                + float(config.low_frequency_boost_change_weight) * change_index
            )
            if best is None or objective < best[0]:
                best = (objective, kp, ki, deficit_index)

    if best is None:
        return None

    _, kp_best, ki_best, _ = best
    boosted_gains = np.asarray([kp_best, ki_best, kd0], dtype=float)
    if np.all(np.abs(boosted_gains - gains) <= 1e-10):
        return None

    boosted = dict(item)
    boosted["gains"] = boosted_gains.astype(np.float32)
    boosted["source"] = f"{item.get('source', 'frequency')}_low_frequency_boost"
    boosted["low_frequency_boost_applied"] = True
    boosted["pre_low_frequency_boost_gains"] = gains.astype(float)
    boosted["score"] = float(
        item.get(
            "pre_low_frequency_penalty_score",
            item.get("total_fit_residual", item.get("fit_residual", item.get("score", 0.0))) or 0.0,
        )
    )
    boosted["low_frequency_boost_change_penalty"] = float(config.low_frequency_boost_change_weight) * float(
        ((kp_best - kp0) / max(kp_max - kp0, 1e-12)) ** 2
        + ((ki_best - ki0) / max(ki_max - ki0, 1e-12)) ** 2
    )
    boosted = score_low_frequency_open_loop_candidate(
        boosted,
        w=w,
        P_theta=P_theta,
        weights=weights,
        target=target,
        integral_target=integral_target,
        config=config,
    )
    boosted["score"] = float(boosted["score"] + boosted["low_frequency_boost_change_penalty"])
    return boosted


def apply_flex_response_penalty(
    candidates: list[dict],
    identification_result: dict,
    config: FlexibleJointProtectedRelayConfig,
) -> list[dict]:
    if not bool(config.use_flex_response_penalty):
        return candidates

    w = np.asarray(identification_result.get("w", np.array([])), dtype=float)
    P_theta = np.asarray(identification_result.get("P_hat", np.array([])), dtype=complex)
    P_flex = np.asarray(identification_result.get("P_flex_hat", np.array([])), dtype=complex)
    coherence = np.asarray(identification_result.get("coherence_curve", np.array([])), dtype=float)
    flex_coherence = np.asarray(identification_result.get("flex_coherence_curve", np.array([])), dtype=float)
    if len(w) == 0 or len(P_theta) != len(w) or len(P_flex) != len(w):
        return candidates

    weights = np.sqrt(np.clip(coherence, 1e-3, 1.0) * np.clip(flex_coherence, 1e-3, 1.0))
    if not np.any(np.isfinite(weights)):
        weights = np.ones_like(w, dtype=float)

    penalized: list[dict] = []
    for item in candidates:
        new_item = dict(item)
        gains = np.asarray(new_item.get("gains", np.zeros(3)), dtype=float)
        if gains.shape != (3,):
            penalized.append(new_item)
            continue

        C = pid_freq_response(gains[0], gains[1], gains[2], w, N=config.pid_filter_n)
        theta_loop = C * P_theta
        flex_closed = (C * P_flex) / (1.0 + theta_loop + 1e-12)
        flex_index = float(np.mean(weights * np.abs(flex_closed) ** 2))
        flex_penalty = float(config.flex_penalty_weight) * flex_index
        old_score = float(new_item.get("score", new_item.get("total_fit_residual", new_item.get("fit_residual", 0.0)) or 0.0))
        new_item["pre_flex_penalty_score"] = old_score
        new_item["flex_response_index"] = flex_index
        new_item["flex_response_penalty"] = flex_penalty
        new_item["score"] = float(old_score + flex_penalty)
        penalized.append(new_item)
    return penalized


def pid_freq_response(Kp: float, Ki: float, Kd: float, w: np.ndarray, N: float) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    s = 1j * w
    return float(Kp) + float(Ki) / (s + 1e-12) + (float(Kd) * s) / (1.0 + s / float(N))


def apply_modal_safety_clip(candidates: list[dict], config: FlexibleJointProtectedRelayConfig) -> list[dict]:
    if not bool(config.enable_modal_safety_clip):
        return candidates

    clipped_candidates: list[dict] = []
    upper = np.asarray([config.output_kp_max, config.output_ki_max, config.output_kd_max], dtype=float)
    lower = np.zeros(3, dtype=float)
    for item in candidates:
        new_item = dict(item)
        gains = np.asarray(new_item.get("gains", np.zeros(3)), dtype=float)
        clipped = np.clip(gains, lower, upper)
        new_item["pre_modal_safety_clip_gains"] = gains.astype(float)
        new_item["gains"] = clipped.astype(np.float32)
        new_item["modal_safety_clip_applied"] = bool(np.any(np.abs(clipped - gains) > 1e-12))
        new_item["modal_safety_clip_limits"] = {
            "kp_max": float(config.output_kp_max),
            "ki_max": float(config.output_ki_max),
            "kd_max": float(config.output_kd_max),
        }
        clipped_candidates.append(new_item)
    return clipped_candidates


def save_plot(
    rollout: dict,
    identification_result: dict,
    modal_constraints: dict,
    candidates: list[dict],
    out_path: Path,
) -> None:
    t = rollout["t"]
    theta_l = rollout["theta_l"]
    theta_m = rollout["theta_m"]
    flex = rollout["flex_deflection"]
    u = rollout["u"]
    u_safe = rollout["u_safe"]
    u_probe = rollout["u_probe"]

    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    fig.suptitle("Flexible-Joint Protected Relay Frequency Prior", fontsize=14)

    axes[0, 0].plot(t, theta_l, color="#0072B2", linewidth=1.7, label="theta_l load")
    axes[0, 0].plot(t, theta_m, color="#D55E00", linewidth=1.3, label="theta_m motor")
    axes[0, 0].axhline(0.0, color="#000000", linewidth=0.8, alpha=0.5)
    axes[0, 0].set_ylabel("angle (rad)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc="best")

    axes[1, 0].plot(t, flex, color="#CC79A7", linewidth=1.5, label="theta_l - theta_m")
    axes[1, 0].axhline(0.0, color="#000000", linewidth=0.8, alpha=0.5)
    axes[1, 0].set_ylabel("flex defl. (rad)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc="best")

    axes[2, 0].plot(t, u, color="#0072B2", linewidth=1.5, label="u total")
    axes[2, 0].plot(t, u_safe, color="#E69F00", linestyle="--", linewidth=1.2, label="u_safe P")
    axes[2, 0].plot(t, u_probe, color="#56B4E9", linestyle=":", linewidth=1.4, label="u_relay probe")
    axes[2, 0].set_xlabel("time (s)")
    axes[2, 0].set_ylabel("torque")
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].legend(loc="best")

    w_full = identification_result.get("w_full", np.array([]))
    P_full = identification_result.get("P_hat_full", np.array([]))
    coherence_full = identification_result.get("coherence_full", np.array([]))
    w_flex_full = identification_result.get("w_flex_full", np.array([]))
    P_flex_full = identification_result.get("P_flex_hat_full", np.array([]))
    flex_coherence_full = identification_result.get("flex_coherence_full", np.array([]))
    w_sel = identification_result.get("w", np.array([]))
    P_sel = identification_result.get("P_hat", np.array([]))
    P_flex_sel = identification_result.get("P_flex_hat", np.array([]))

    freq_full = np.asarray(w_full, dtype=float) / (2.0 * np.pi)
    freq_flex_full = np.asarray(w_flex_full, dtype=float) / (2.0 * np.pi)
    freq_sel = np.asarray(w_sel, dtype=float) / (2.0 * np.pi)
    mag_full = np.abs(P_full)
    mag_sel = np.abs(P_sel)
    mag_flex_full = np.abs(P_flex_full)
    mag_flex_sel = np.abs(P_flex_sel)
    phase_full = np.rad2deg(np.unwrap(np.angle(P_full))) if len(P_full) else np.array([])
    phase_flex_full = np.rad2deg(np.unwrap(np.angle(P_flex_full))) if len(P_flex_full) else np.array([])

    axes[0, 1].semilogy(freq_full, mag_full, color="#0072B2", linewidth=1.4, label="|P theta_l|")
    if len(freq_flex_full):
        axes[0, 1].semilogy(freq_flex_full, mag_flex_full, color="#CC79A7", linewidth=1.2, label="|P flex|")
    if len(freq_sel):
        axes[0, 1].scatter(freq_sel, mag_sel, color="#000000", s=18, zorder=5, label="selected")
        axes[0, 1].scatter(freq_sel, mag_flex_sel, color="#CC79A7", s=16, zorder=5, marker="x")
    mark_flex_mode(axes[0, 1], modal_constraints)
    axes[0, 1].set_ylabel("magnitude")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="best")

    axes[1, 1].plot(freq_full, phase_full, color="#D55E00", linewidth=1.4, label="theta_l phase")
    if len(freq_flex_full):
        axes[1, 1].plot(freq_flex_full, phase_flex_full, color="#CC79A7", linewidth=1.2, label="flex phase")
    mark_flex_mode(axes[1, 1], modal_constraints)
    axes[1, 1].set_ylabel("phase (deg)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(loc="best")

    axes[2, 1].plot(freq_full, coherence_full, color="#009E73", linewidth=1.4, label="theta_l coherence")
    if len(freq_flex_full):
        axes[2, 1].plot(freq_flex_full, flex_coherence_full, color="#CC79A7", linewidth=1.2, label="flex coherence")
    if len(freq_sel):
        axes[2, 1].scatter(freq_sel, np.interp(w_sel, w_full, coherence_full), color="#000000", s=18, zorder=5)
    mark_flex_mode(axes[2, 1], modal_constraints)
    axes[2, 1].set_xlabel("frequency (Hz)")
    axes[2, 1].set_ylabel("coherence")
    axes[2, 1].set_ylim(-0.05, 1.05)
    axes[2, 1].grid(True, alpha=0.3)
    axes[2, 1].legend(loc="best")

    if candidates:
        best = candidates[0]
        gains = np.asarray(best["gains"], dtype=float)
        fig.text(
            0.01,
            0.01,
            f"best candidate: Kp={gains[0]:.4f}, Ki={gains[1]:.4f}, Kd={gains[2]:.4f}, "
            f"source={best.get('source')}, style={best.get('style_label')}",
            fontsize=9,
        )

    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def mark_flex_mode(ax, modal_constraints: dict) -> None:
    flex_mode = modal_constraints.get("frequency_prior_constraints", {}).get("flex_mode")
    if flex_mode is None:
        return
    flex_hz = float(flex_mode["frequency_hz"])
    ax.axvline(flex_hz, color="#000000", linestyle=":", linewidth=1.0, alpha=0.6)


def serialize_identification_result(result: dict) -> dict:
    w = np.asarray(result.get("w", np.array([])), dtype=float)
    P = np.asarray(result.get("P_hat", np.array([])), dtype=complex)
    coh = np.asarray(result.get("coherence_curve", np.array([])), dtype=float)
    P_flex = np.asarray(result.get("P_flex_hat", np.array([])), dtype=complex)
    flex_coh = np.asarray(result.get("flex_coherence_curve", np.array([])), dtype=float)
    w_full = np.asarray(result.get("w_full", np.array([])), dtype=float)
    P_full = np.asarray(result.get("P_hat_full", np.array([])), dtype=complex)
    coh_full = np.asarray(result.get("coherence_full", np.array([])), dtype=float)
    w_flex_full = np.asarray(result.get("w_flex_full", np.array([])), dtype=float)
    P_flex_full = np.asarray(result.get("P_flex_hat_full", np.array([])), dtype=complex)
    flex_coh_full = np.asarray(result.get("flex_coherence_full", np.array([])), dtype=float)
    return {
        "ok": bool(result.get("ok", False)),
        "reason": result.get("reason"),
        "coherence": none_or_float(result.get("coherence")),
        "flex_coherence": none_or_float(result.get("flex_coherence")),
        "usable_points": int(result.get("usable_points", 0)),
        "high_coherence_points": int(result.get("high_coherence_points", 0)),
        "selected_w_rad_s": w.tolist(),
        "selected_f_hz": (w / (2.0 * np.pi)).tolist(),
        "selected_P_hat_real": np.real(P).tolist(),
        "selected_P_hat_imag": np.imag(P).tolist(),
        "selected_P_hat_mag": np.abs(P).tolist(),
        "selected_P_hat_phase_deg": np.rad2deg(np.angle(P)).tolist(),
        "selected_coherence": coh.tolist(),
        "selected_P_flex_hat_real": np.real(P_flex).tolist(),
        "selected_P_flex_hat_imag": np.imag(P_flex).tolist(),
        "selected_P_flex_hat_mag": np.abs(P_flex).tolist(),
        "selected_P_flex_hat_phase_deg": np.rad2deg(np.angle(P_flex)).tolist(),
        "selected_flex_coherence": flex_coh.tolist(),
        "full_w_rad_s": w_full.tolist(),
        "full_f_hz": (w_full / (2.0 * np.pi)).tolist(),
        "full_P_hat_mag": np.abs(P_full).tolist(),
        "full_P_hat_phase_deg": np.rad2deg(np.angle(P_full)).tolist(),
        "full_coherence": coh_full.tolist(),
        "full_flex_w_rad_s": w_flex_full.tolist(),
        "full_flex_f_hz": (w_flex_full / (2.0 * np.pi)).tolist(),
        "full_P_flex_hat_mag": np.abs(P_flex_full).tolist(),
        "full_P_flex_hat_phase_deg": np.rad2deg(np.angle(P_flex_full)).tolist(),
        "full_flex_coherence": flex_coh_full.tolist(),
        "selected_w_max": none_or_float(result.get("selected_w_max")),
        "analysis_samples": int(result.get("analysis_samples", 0)),
    }


def serialize_candidates(candidates: list[dict]) -> list[dict]:
    out = []
    for item in candidates:
        clean = {}
        for key, value in item.items():
            if key == "gains":
                clean[key] = np.asarray(value, dtype=float).tolist()
            elif isinstance(value, np.generic):
                clean[key] = value.item()
            elif isinstance(value, np.ndarray):
                clean[key] = value.tolist()
            else:
                clean[key] = value
        out.append(clean)
    return out


def none_or_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def main() -> None:
    config = build_config(parse_args())
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    modal_constraints = estimate_modal_constraints(config)
    rollout = run_protected_relay_identification(config)
    identification_result = estimate_relay_frf(rollout, config, modal_constraints)
    candidates = generate_pid_prior_candidates(identification_result, config)

    plot_path = out_dir / "flexible_joint_protected_relay_prior.png"
    save_plot(rollout, identification_result, modal_constraints, candidates, plot_path)

    summary = {
        "method": "modal-constrained protected relay identification with P-only safety stabilizer",
        "object_definition": {
            "input": "motor torque u",
            "output": "load angle theta_l",
            "state": ["theta_l", "theta_l_dot", "theta_m", "theta_m_dot"],
        },
        "safety_controller": {
            "type": "low-bandwidth P-only stabilizer",
            "law": "u_safe = Kp_safe * (reference - theta_l_measured)",
            "kp_safe": config.safety_kp,
            "note": "This safety P controller is only used during identification; the frequency-prior PID candidates are the method output.",
        },
        "config": asdict(config),
        "modal_constraints": modal_constraints,
        "identification": serialize_identification_result(identification_result),
        "candidate_pid_priors": serialize_candidates(candidates),
        "best_candidate": serialize_candidates(candidates[:1])[0] if candidates else None,
        "rollout_metrics": {
            "abort_reason": rollout["abort_reason"],
            "max_abs_theta_l": float(np.max(np.abs(rollout["theta_l"]))),
            "max_abs_flex_deflection": float(np.max(np.abs(rollout["flex_deflection"]))),
            "max_abs_u": float(np.max(np.abs(rollout["u"]))),
            "saturation_fraction": float(np.mean(rollout["saturated"])),
        },
        "plot_path": str(plot_path),
    }
    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Flexible Joint Protected Relay Frequency Prior ===")
    print(f"Safety stabilizer: P-only, Kp_safe={config.safety_kp:.5f}")
    print(f"Relay amplitude={config.relay_amplitude:.5f}, hysteresis={config.relay_hysteresis:.5f}")
    print(f"Abort reason: {rollout['abort_reason']}")
    print(
        "FRF identification: "
        f"ok={identification_result['ok']}, coherence={identification_result['coherence']:.4f}, "
        f"usable_points={identification_result['usable_points']}"
    )
    if candidates:
        best = candidates[0]
        gains = np.asarray(best["gains"], dtype=float)
        print(
            "Best PID prior candidate: "
            f"Kp={gains[0]:.5f}, Ki={gains[1]:.5f}, Kd={gains[2]:.5f}, "
            f"source={best.get('source')}, style={best.get('style_label')}, score={best.get('score')}"
        )
    print(f"Saved plot: {plot_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
