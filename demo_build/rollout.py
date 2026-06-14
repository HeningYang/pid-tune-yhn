from __future__ import annotations

import numpy as np

from srail_env.pid import PIDConfig, PIDController
from srail_env.plant import SecondOrderDelayPlant, SecondOrderDelayPlantConfig


def rollout_with_pid(
    plant_config: SecondOrderDelayPlantConfig,
    pid_config: PIDConfig,
    gains,
    setpoint,
    n_steps,
    disturbance_std=0.0,
    y0=0.0,
    ydot0=0.0,
    u0=0.0,
    seed=None,
    probe_amplitude=0.0,
    probe_freqs_hz=None,
    setpoint_schedule=None,
    setpoint_switch_step=None,
    setpoint_after=None,
):
    rng = np.random.default_rng(seed)
    plant = SecondOrderDelayPlant(plant_config)
    pid = PIDController(pid_config)

    current_y = plant.reset(y0=y0, ydot0=ydot0, u0=u0)
    pid.reset()

    dt = float(plant_config.dt)
    setpoint = float(setpoint)
    gains = np.asarray(gains, dtype=np.float32)

    t = np.arange(int(n_steps), dtype=np.float32) * dt
    r = _build_setpoint_profile(
        n_steps=int(n_steps),
        default_setpoint=setpoint,
        setpoint_schedule=setpoint_schedule,
        setpoint_switch_step=setpoint_switch_step,
        setpoint_after=setpoint_after,
    )
    y = np.zeros(int(n_steps), dtype=np.float32)
    y_meas = np.zeros(int(n_steps), dtype=np.float32)
    u_pid = np.zeros(int(n_steps), dtype=np.float32)
    u_probe = np.zeros(int(n_steps), dtype=np.float32)
    u_plant = np.zeros(int(n_steps), dtype=np.float32)
    u = np.zeros(int(n_steps), dtype=np.float32)
    e = np.zeros(int(n_steps), dtype=np.float32)

    for k in range(int(n_steps)):
        measurement = float(current_y + rng.normal(0.0, disturbance_std))
        current_setpoint = float(r[k])
        control_error = current_setpoint - measurement
        current_u_pid = pid.step(error=control_error, gains=gains, output=measurement)
        current_probe = _probe_signal(
            t=float(k) * dt,
            amplitude=float(probe_amplitude),
            freqs_hz=probe_freqs_hz,
        )
        current_u = float(current_u_pid + current_probe)
        if pid_config.u_min is not None:
            current_u = max(float(pid_config.u_min), current_u)
        if pid_config.u_max is not None:
            current_u = min(float(pid_config.u_max), current_u)
        current_y = plant.step(current_u)

        y[k] = float(current_y)
        y_meas[k] = float(measurement)
        u_pid[k] = float(current_u_pid)
        u_probe[k] = float(current_probe)
        u_plant[k] = float(current_u)
        u[k] = float(current_u)
        e[k] = float(current_setpoint - current_y)

    mse = float(np.mean(e**2))
    ise = float(np.sum(e**2) * dt)
    iae = float(np.sum(np.abs(e)) * dt)
    overshoot = float(np.max(np.maximum(y - r, 0.0))) if len(y) else 0.0
    terminal_error = float(e[-1]) if len(e) else float(r[-1] - current_y)
    max_abs_u = float(np.max(np.abs(u))) if len(u) else 0.0
    max_abs_y = float(np.max(np.abs(y))) if len(y) else abs(current_y)

    return {
        "t": t,
        "r": r,
        "y": y,
        "y_meas": y_meas,
        "u_pid": u_pid,
        "u_probe": u_probe,
        "u_plant": u_plant,
        "u": u,
        "e": e,
        "gains": gains.astype(np.float32),
        "setpoint": float(r[-1]) if len(r) else setpoint,
        "setpoint_initial": float(r[0]) if len(r) else setpoint,
        "mse": mse,
        "ise": ise,
        "iae": iae,
        "overshoot": overshoot,
        "terminal_error": terminal_error,
        "final_y": float(current_y),
        "final_ydot": float(plant.ydot),
        "final_u": float(u[-1]) if len(u) else 0.0,
        "max_abs_u": max_abs_u,
        "max_abs_y": max_abs_y,
    }


def summarize_window_state(rollout: dict) -> np.ndarray:
    return summarize_window_arrays(
        r=np.asarray(rollout["r"], dtype=np.float32),
        y=np.asarray(rollout["y"], dtype=np.float32),
        u=np.asarray(rollout["u"], dtype=np.float32),
        e=np.asarray(rollout["e"], dtype=np.float32),
        dt=float(rollout["t"][1] - rollout["t"][0]) if len(rollout["t"]) >= 2 else 0.0,
    )


def summarize_window_arrays(
    *,
    r: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    e: np.ndarray,
    dt: float,
    u_limit: float | None = 50.0,
) -> np.ndarray:
    r = np.asarray(r, dtype=np.float32).reshape(-1)
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    u = np.asarray(u, dtype=np.float32).reshape(-1)
    e = np.asarray(e, dtype=np.float32).reshape(-1)
    if len(r) == 0 or len(y) == 0 or len(u) == 0 or len(e) == 0:
        raise ValueError("Window arrays must be non-empty.")

    dt = max(float(dt), 1e-6)
    dy = np.diff(y) / dt if len(y) >= 2 else np.zeros(1, dtype=np.float32)
    de = np.diff(e) / dt if len(e) >= 2 else np.zeros(1, dtype=np.float32)
    du = np.diff(u) / dt if len(u) >= 2 else np.zeros(1, dtype=np.float32)

    mean_abs_e = float(np.mean(np.abs(e)))
    rmse_e = float(np.sqrt(np.mean(e**2)))
    iae = float(np.sum(np.abs(e)) * dt)
    return np.array(
        [
            float(r[-1]),
            float(y[-1]),
            float(e[-1]),
            mean_abs_e,
            rmse_e,
            iae,
            float(dy[-1]) if len(dy) else 0.0,
            float(de[-1]) if len(de) else 0.0,
            float(u[-1]),
            float(np.sqrt(np.mean(du**2))) if len(du) else 0.0,
            float(np.max(np.abs(u))) if len(u) else 0.0,
        ],
        dtype=np.float32,
    )


def slice_rollout_window(rollout: dict, start: int, length: int) -> dict:
    end = int(start + length)
    dt = float(rollout["t"][1] - rollout["t"][0]) if len(rollout["t"]) >= 2 else 0.0
    y = np.asarray(rollout["y"][start:end], dtype=np.float32)
    y_meas = np.asarray(rollout["y_meas"][start:end], dtype=np.float32)
    u_pid = np.asarray(rollout["u_pid"][start:end], dtype=np.float32)
    u_probe = np.asarray(rollout["u_probe"][start:end], dtype=np.float32)
    u_plant = np.asarray(rollout["u_plant"][start:end], dtype=np.float32)
    u = np.asarray(rollout["u"][start:end], dtype=np.float32)
    e = np.asarray(rollout["e"][start:end], dtype=np.float32)
    r = np.asarray(rollout["r"][start:end], dtype=np.float32)
    t = np.asarray(rollout["t"][start:end], dtype=np.float32)

    mse = float(np.mean(e**2))
    ise = float(np.sum(e**2) * dt)
    iae = float(np.sum(np.abs(e)) * dt)
    setpoint = float(r[-1])
    overshoot = float(np.max(np.maximum(y - r, 0.0)))
    terminal_error = float(e[-1])
    max_abs_u = float(np.max(np.abs(u)))
    max_abs_y = float(np.max(np.abs(y)))
    if len(y) >= 2 and dt > 0.0:
        final_ydot = float((y[-1] - y[-2]) / dt)
    else:
        final_ydot = 0.0

    return {
        "t": t,
        "r": r,
        "y": y,
        "y_meas": y_meas,
        "u_pid": u_pid,
        "u_probe": u_probe,
        "u_plant": u_plant,
        "u": u,
        "e": e,
        "gains": np.asarray(rollout["gains"], dtype=np.float32),
        "setpoint": setpoint,
        "mse": mse,
        "ise": ise,
        "iae": iae,
        "overshoot": overshoot,
        "terminal_error": terminal_error,
        "final_y": float(y[-1]),
        "final_ydot": final_ydot,
        "final_u": float(u[-1]),
        "max_abs_u": max_abs_u,
        "max_abs_y": max_abs_y,
    }


def reward_from_rollout(rollout: dict) -> float:
    return -float(rollout["mse"])


def is_safe_rollout(rollout: dict, pid_config: PIDConfig, setpoint: float) -> bool:
    if not np.isfinite(rollout["mse"]):
        return False
    if not np.isfinite(rollout["terminal_error"]):
        return False
    output_bound = max(5.0, 5.0 * abs(float(setpoint)))
    if rollout["max_abs_y"] > output_bound:
        return False
    if pid_config.u_max is not None and rollout["max_abs_u"] > abs(pid_config.u_max):
        return False
    return True


def _probe_signal(t: float, amplitude: float, freqs_hz) -> float:
    if amplitude <= 0.0 or not freqs_hz:
        return 0.0
    probe = sum(np.sin(2.0 * np.pi * float(freq) * t) for freq in freqs_hz) / len(freqs_hz)
    return float(amplitude * probe)


def _build_setpoint_profile(
    *,
    n_steps: int,
    default_setpoint: float,
    setpoint_schedule=None,
    setpoint_switch_step=None,
    setpoint_after=None,
) -> np.ndarray:
    if setpoint_schedule is not None:
        profile = np.asarray(setpoint_schedule, dtype=np.float32).reshape(-1)
        if len(profile) != int(n_steps):
            raise ValueError("setpoint_schedule length must equal n_steps.")
        return profile

    profile = np.full(int(n_steps), float(default_setpoint), dtype=np.float32)
    if setpoint_switch_step is not None and setpoint_after is not None:
        switch_step = int(np.clip(int(setpoint_switch_step), 0, int(n_steps)))
        profile[switch_step:] = float(setpoint_after)
    return profile
