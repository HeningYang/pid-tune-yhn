from __future__ import annotations

import numpy as np
STATE_DIM = 12


def build_desired_trajectory(t: np.ndarray, horizon_seconds: float, trajectory: str = "circular") -> np.ndarray:
    trajectory = trajectory.lower()
    t = np.asarray(t, dtype=float).reshape(-1)
    desired = np.zeros((len(t), STATE_DIM), dtype=np.float32)

    def fill_state(index: int, values: np.ndarray) -> None:
        desired[:, index] = np.asarray(values, dtype=np.float32)

    if trajectory == "point":
        fill_state(6, np.ones_like(t))
        fill_state(8, np.ones_like(t))
        fill_state(10, np.ones_like(t))
    elif trajectory == "circular":
        radius = 1.0
        omega = 2.0 * np.pi / horizon_seconds
        fill_state(6, np.ones_like(t))
        fill_state(8, 1.0 + radius * np.cos(omega * t))
        fill_state(10, 1.0 + radius * np.sin(omega * t))
    elif trajectory == "sine":
        omega = 2.0 * np.pi / horizon_seconds
        fill_state(6, 1.0 + 0.3 * np.sin(omega * t))
        fill_state(8, 1.0 + np.sin(omega * t))
        fill_state(10, 1.0 + np.cos(omega * t))
    elif trajectory == "helical":
        omega = 4.0 * np.pi / horizon_seconds
        fill_state(4, np.deg2rad(5.0 * np.sin(5.0 * np.pi / horizon_seconds * t)))
        fill_state(6, 0.05 * t)
        fill_state(8, np.cos(omega * t))
        fill_state(10, np.sin(omega * t))
    elif trajectory == "parabolic":
        alpha = 0.01
        beta = 0.01
        gamma = 0.005
        fill_state(6, gamma * t**2)
        fill_state(8, alpha * t**2)
        fill_state(10, beta * t**2)
    elif trajectory == "square":
        fill_state(4, np.deg2rad(10.0 * _square_wave(5.0 * np.pi / horizon_seconds * t)))
        fill_state(6, np.ones_like(t))
        fill_state(8, 1.0 + _square_wave(4.0 * np.pi / horizon_seconds * t))
        fill_state(10, 1.0 + _square_wave(4.0 * np.pi / horizon_seconds * (t - horizon_seconds / 8.0)))
    else:
        raise ValueError(f"Unknown trajectory: {trajectory}")

    if len(t) >= 2:
        dt = float(t[1] - t[0])
        desired[:, 1] = _finite_difference(desired[:, 0], dt)
        desired[:, 3] = _finite_difference(desired[:, 2], dt)
        desired[:, 5] = _finite_difference(desired[:, 4], dt)
        desired[:, 7] = _finite_difference(desired[:, 6], dt)
        desired[:, 9] = _finite_difference(desired[:, 8], dt)
        desired[:, 11] = _finite_difference(desired[:, 10], dt)
    return desired


def _finite_difference(values: np.ndarray, dt: float) -> np.ndarray:
    diff = np.zeros_like(values, dtype=np.float32)
    if len(values) >= 2 and dt > 0.0:
        diff[1:] = np.diff(values) / dt
        diff[0] = diff[1]
    return diff


def _square_wave(phase: np.ndarray) -> np.ndarray:
    return np.where(np.sin(phase) >= 0.0, 1.0, -1.0).astype(np.float32)
