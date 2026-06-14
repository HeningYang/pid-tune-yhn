from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .controller import CascadePIDConfig, CascadePIDGains, QuadcopterCascadePIDController
from .dynamics import QuadcopterDynamicsConfig, QuadcopterPlant
from .trajectory import build_desired_trajectory


@dataclass
class QuadcopterRolloutConfig:
    dt: float = 0.01
    horizon_seconds: float = 10.0
    trajectory: str = "circular"
    disturbance_scale: float = 0.0
    uncertainty: bool = False
    angle_noise_std_deg: float = 0.0
    linear_noise_std: float = 0.0


def rollout_with_static_pid(
    *,
    gains: CascadePIDGains | None = None,
    rollout_config: QuadcopterRolloutConfig | None = None,
    dynamics_config: QuadcopterDynamicsConfig | None = None,
    controller_config: CascadePIDConfig | None = None,
    seed: int | None = None,
) -> dict:
    rollout_config = rollout_config or QuadcopterRolloutConfig()
    dynamics_config = dynamics_config or QuadcopterDynamicsConfig(
        dt=rollout_config.dt,
        disturbance_scale=rollout_config.disturbance_scale,
    )
    controller_config = controller_config or CascadePIDConfig(
        dt=rollout_config.dt,
        thrust_min=0.0,
        thrust_max=50.0,
        torque_min=-20.0,
        torque_max=20.0,
        integral_limit_inner=20.0,
        integral_limit_outer=5.0,
    )
    gains = gains or CascadePIDGains()

    plant = QuadcopterPlant(dynamics_config)
    controller = QuadcopterCascadePIDController(controller_config)
    rng = np.random.default_rng(seed)

    t = np.arange(0.0, rollout_config.horizon_seconds + rollout_config.dt, rollout_config.dt, dtype=np.float32)
    n_steps = len(t) - 1
    desired = build_desired_trajectory(t[:-1], rollout_config.horizon_seconds, rollout_config.trajectory)

    plant.reset(seed=seed)
    controller.reset()

    state_hist = np.zeros((n_steps + 1, plant.state_dim), dtype=np.float32)
    state_hist[0] = plant.state.astype(np.float32)
    measured_hist = np.zeros((n_steps, 12), dtype=np.float32)
    desired_hist = np.zeros((n_steps, 12), dtype=np.float32)
    control_hist = np.zeros((n_steps, 4), dtype=np.float32)
    aux_hist = np.zeros((n_steps, 2), dtype=np.float32)
    error_hist = np.zeros((n_steps, 12), dtype=np.float32)
    mass_hist = np.zeros(n_steps, dtype=np.float32)

    for k in range(n_steps):
        current_state = plant.rigid_state
        measured_state = _add_measurement_noise(
            current_state,
            rng=rng,
            angle_noise_std_deg=rollout_config.angle_noise_std_deg,
            linear_noise_std=rollout_config.linear_noise_std,
        )
        target_state = desired[k]
        mass = _mass_profile(
            base_mass=dynamics_config.mass,
            step_index=k,
            n_steps=n_steps,
            enabled=rollout_config.uncertainty,
        )
        control, aux = controller.step(measured_state, target_state, gains)
        next_state = plant.step(control, mass=mass)

        state_hist[k + 1] = next_state.astype(np.float32)
        measured_hist[k] = measured_state.astype(np.float32)
        desired_hist[k] = target_state.astype(np.float32)
        control_hist[k] = control.astype(np.float32)
        aux_hist[k] = np.array([aux["phi_cmd"], aux["theta_cmd"]], dtype=np.float32)
        error_hist[k] = (target_state - current_state).astype(np.float32)
        mass_hist[k] = float(mass)

    metrics = _compute_metrics(
        desired=desired_hist,
        state=state_hist[1:, :12],
        control=control_hist,
    )

    return {
        "t": t[:-1],
        "state": state_hist,
        "measured_state": measured_hist,
        "desired_state": desired_hist,
        "control": control_hist,
        "error": error_hist,
        "aux_commands": aux_hist,
        "mass": mass_hist,
        "trajectory": rollout_config.trajectory,
        "gains": gains,
        **metrics,
    }


def _add_measurement_noise(
    state: np.ndarray,
    *,
    rng: np.random.Generator,
    angle_noise_std_deg: float,
    linear_noise_std: float,
) -> np.ndarray:
    noisy = np.asarray(state, dtype=float).copy()
    if angle_noise_std_deg > 0.0:
        angle_std = np.deg2rad(angle_noise_std_deg)
        noisy[[0, 2, 4]] += rng.normal(0.0, angle_std, size=3)
    if linear_noise_std > 0.0:
        noisy[[6, 8, 10]] += rng.normal(0.0, linear_noise_std, size=3)
    return noisy


def _mass_profile(*, base_mass: float, step_index: int, n_steps: int, enabled: bool) -> float:
    if not enabled:
        return float(base_mass)
    phase = step_index / max(n_steps, 1)
    if phase < 0.2:
        return float(base_mass)
    if phase < 0.4:
        return float(2.0 * base_mass)
    if phase < 0.6:
        return float(3.0 * base_mass)
    if phase < 0.8:
        return float(2.0 * base_mass)
    return float(base_mass)


def _compute_metrics(*, desired: np.ndarray, state: np.ndarray, control: np.ndarray) -> dict:
    pos_err = desired[:, [6, 8, 10]] - state[:, [6, 8, 10]]
    att_err = desired[:, [0, 2, 4]] - state[:, [0, 2, 4]]
    pos_rmse = np.sqrt(np.mean(pos_err**2, axis=0))
    att_rmse = np.sqrt(np.mean(att_err**2, axis=0))
    z_overshoot = float(np.max(np.maximum(state[:, 6] - desired[:, 6], 0.0)))
    max_abs_control = np.max(np.abs(control), axis=0)
    return {
        "position_rmse": pos_rmse.astype(np.float32),
        "attitude_rmse": att_rmse.astype(np.float32),
        "z_overshoot": z_overshoot,
        "terminal_position_error": pos_err[-1].astype(np.float32),
        "terminal_attitude_error": att_err[-1].astype(np.float32),
        "max_abs_control": max_abs_control.astype(np.float32),
    }
