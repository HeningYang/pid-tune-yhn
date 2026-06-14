from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from srail_env.plant import SecondOrderDelayPlant, SecondOrderDelayPlantConfig


@dataclass
class RelayIdentificationConfig:
    dt: float = 0.1
    relay_amplitude: float = 6.0
    hysteresis: float = 0.2
    integrator_gain: float = 0.25
    integral_limit: float | None = 40.0
    u_min: float | None = -50.0
    u_max: float | None = 50.0


def rollout_with_relay_identification(
    plant_config: SecondOrderDelayPlantConfig,
    ident_config: RelayIdentificationConfig,
    *,
    setpoint: float,
    n_steps: int,
    disturbance_std: float = 0.0,
    y0: float = 0.0,
    ydot0: float = 0.0,
    u0: float = 0.0,
    seed: int | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    plant = SecondOrderDelayPlant(plant_config)
    current_y = plant.reset(y0=y0, ydot0=ydot0, u0=u0)

    dt = float(ident_config.dt)
    setpoint = float(setpoint)
    relay_state = 1.0
    integral = 0.0

    t = np.arange(int(n_steps), dtype=np.float32) * dt
    y = np.zeros(int(n_steps), dtype=np.float32)
    y_meas = np.zeros(int(n_steps), dtype=np.float32)
    u = np.zeros(int(n_steps), dtype=np.float32)
    u_probe = np.zeros(int(n_steps), dtype=np.float32)
    u_plant = np.zeros(int(n_steps), dtype=np.float32)
    e = np.zeros(int(n_steps), dtype=np.float32)
    r = np.full(int(n_steps), setpoint, dtype=np.float32)

    for k in range(int(n_steps)):
        measurement = float(current_y + rng.normal(0.0, disturbance_std))
        error = setpoint - measurement
        relay_state = _relay_state_update(
            error=error,
            relay_state=relay_state,
            hysteresis=float(ident_config.hysteresis),
        )
        integral += error * dt
        if ident_config.integral_limit is not None:
            integral = float(np.clip(integral, -abs(ident_config.integral_limit), abs(ident_config.integral_limit)))
        relay_u = float(ident_config.relay_amplitude) * relay_state
        integral_u = float(ident_config.integrator_gain) * integral
        current_u = relay_u + integral_u
        if ident_config.u_min is not None:
            current_u = max(float(ident_config.u_min), current_u)
        if ident_config.u_max is not None:
            current_u = min(float(ident_config.u_max), current_u)

        current_y = plant.step(current_u)

        y[k] = float(current_y)
        y_meas[k] = float(measurement)
        u[k] = float(current_u)
        u_probe[k] = float(relay_u)
        u_plant[k] = float(current_u)
        e[k] = float(setpoint - current_y)

    mse = float(np.mean(e**2))
    ise = float(np.sum(e**2) * dt)
    iae = float(np.sum(np.abs(e)) * dt)
    overshoot = float(max(0.0, np.max(y) - setpoint))
    terminal_error = float(e[-1]) if len(e) else float(setpoint - current_y)
    max_abs_u = float(np.max(np.abs(u))) if len(u) else 0.0
    max_abs_y = float(np.max(np.abs(y))) if len(y) else abs(current_y)

    return {
        "t": t,
        "r": r,
        "y": y,
        "y_meas": y_meas,
        "u_pid": np.zeros_like(u),
        "u_probe": u_probe,
        "u_plant": u_plant,
        "u": u,
        "e": e,
        "gains": np.array([np.nan, np.nan, np.nan], dtype=np.float32),
        "setpoint": setpoint,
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
        "identification_mode": "relay",
    }


def _relay_state_update(*, error: float, relay_state: float, hysteresis: float) -> float:
    if error > hysteresis:
        return 1.0
    if error < -hysteresis:
        return -1.0
    return float(relay_state)
