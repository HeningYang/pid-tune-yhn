from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class FlexibleJointDynamicsConfig:
    dt: float = 0.001

    I: float = 0.031
    J: float = 0.004
    k: float = 31.0
    m0gl: float = 0.8

    uncertainty: bool = False
    I_scale: float = 1.0
    J_scale: float = 1.0
    k_scale: float = 1.0
    m0gl_scale: float = 1.0

    disturbance_type: str = "none"
    disturbance_location: str = "motor"
    disturbance_amplitude: float = 0.0
    disturbance_frequency: float = 1.0
    disturbance_start_time: float = 1.0

    process_noise_std: float = 0.0


class FlexibleJointPlant:
    """
    Single-link flexible-joint manipulator.

    State:
        x = [theta_l, theta_l_dot, theta_m, theta_m_dot]
    Control:
        u = motor torque
    """

    def __init__(self, config: FlexibleJointDynamicsConfig | None = None):
        self.config = config or FlexibleJointDynamicsConfig()
        self.rng = np.random.default_rng()
        self.state = np.zeros(4, dtype=np.float64)
        self.time = 0.0

        self._set_effective_params()

    def _set_effective_params(self) -> None:
        cfg = self.config
        self.I = cfg.I * cfg.I_scale
        self.J = cfg.J * cfg.J_scale
        self.k = cfg.k * cfg.k_scale
        self.m0gl = cfg.m0gl * cfg.m0gl_scale

        self.a = self.m0gl / self.I
        self.b = self.k / self.I
        self.c = self.k / self.J
        self.d = 1.0 / self.J

    def reset(self, state: np.ndarray | None = None, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.time = 0.0
        self._set_effective_params()

        if state is None:
            self.state = np.zeros(4, dtype=np.float64)
        else:
            state = np.asarray(state, dtype=np.float64)
            if state.shape != (4,):
                raise ValueError(f"state must have shape (4,), got {state.shape}")
            self.state = state.copy()

        return self.state.copy()

    def disturbance(self, t: float) -> float:
        cfg = self.config
        A = cfg.disturbance_amplitude

        if cfg.disturbance_type == "none":
            return 0.0

        if cfg.disturbance_type == "constant":
            return A

        if cfg.disturbance_type == "sine":
            return A * np.sin(2.0 * np.pi * cfg.disturbance_frequency * t)

        if cfg.disturbance_type == "step":
            return A if t >= cfg.disturbance_start_time else 0.0

        if cfg.disturbance_type == "random":
            return A * self.rng.standard_normal()

        raise ValueError(f"Unknown disturbance_type: {cfg.disturbance_type}")

    def _f(self, state: np.ndarray, u: float, t: float) -> np.ndarray:
        z1, z2, z3, z4 = state
        dist = self.disturbance(t)
        if self.config.disturbance_location not in ("motor", "load", "both"):
            raise ValueError(f"Unknown disturbance_location: {self.config.disturbance_location}")

        load_dist = dist if self.config.disturbance_location in ("load", "both") else 0.0
        motor_dist = dist if self.config.disturbance_location in ("motor", "both") else 0.0

        dz1 = z2
        dz2 = -self.a * np.sin(z1) - self.b * (z1 - z3) + load_dist / self.I
        dz3 = z4
        dz4 = self.c * (z1 - z3) + self.d * (u + motor_dist)

        dx = np.array([dz1, dz2, dz3, dz4], dtype=np.float64)

        if self.config.process_noise_std > 0:
            dx += self.config.process_noise_std * self.rng.standard_normal(4)

        return dx

    def step(self, u: float) -> np.ndarray:
        dt = self.config.dt
        x = self.state
        t = self.time

        k1 = self._f(x, u, t)
        k2 = self._f(x + 0.5 * dt * k1, u, t + 0.5 * dt)
        k3 = self._f(x + 0.5 * dt * k2, u, t + 0.5 * dt)
        k4 = self._f(x + dt * k3, u, t + dt)

        self.state = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        self.time += dt
        return self.state.copy()

    def output(self) -> np.ndarray:
        return self.state.copy()
