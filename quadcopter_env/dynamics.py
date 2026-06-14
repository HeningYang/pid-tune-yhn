from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class QuadcopterDynamicsConfig:
    dt: float = 0.01
    mass: float = 0.65
    gravity: float = 9.81
    arm_length: float = 0.23
    jx: float = 7.5e-3
    jy: float = 7.5e-3
    jz: float = 1.3e-2
    jr: float = 1e-5
    thrust_coef: float = 3.13e-5
    drag_coef: float = 7.5e-5
    disturbance_scale: float = 0.0
    disturbance_tau: float = 3.2
    disturbance_rho: float = 200.0


class QuadcopterPlant:
    """
    Simplified rigid-body quadcopter model migrated from the A2C project.

    State layout:
        [phi, phi_dot, theta, theta_dot, psi, psi_dot, z, z_dot, x, x_dot, y, y_dot]

    When disturbance dynamics are enabled, three extra Gaussian-Markov states are appended:
        [d1, d2, d3]
    """

    def __init__(self, config: QuadcopterDynamicsConfig):
        self.config = config
        if config.dt <= 0:
            raise ValueError("dt must be positive")
        if config.mass <= 0:
            raise ValueError("mass must be positive")
        if min(config.jx, config.jy, config.jz) <= 0:
            raise ValueError("inertia terms must be positive")

        self.a1 = (config.jy - config.jz) / config.jx
        self.a2 = (config.jz - config.jx) / config.jy
        self.a3 = (config.jx - config.jy) / config.jz
        self.b1 = config.arm_length / config.jx
        self.b2 = config.arm_length / config.jy
        self.b3 = 1.0 / config.jz

        self.state_dim = 15 if config.disturbance_scale > 0.0 else 12
        self.state = np.zeros(self.state_dim, dtype=float)
        self.rng = np.random.default_rng(0)

    def reset(self, state: np.ndarray | None = None, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state[:] = 0.0
        if state is not None:
            arr = np.asarray(state, dtype=float).reshape(-1)
            if arr.shape[0] != self.state_dim:
                raise ValueError(f"Expected state dimension {self.state_dim}, got {arr.shape[0]}.")
            self.state[:] = arr
        return self.state.copy()

    @property
    def rigid_state(self) -> np.ndarray:
        return self.state[:12].copy()

    def step(self, control: np.ndarray | list[float] | tuple[float, float, float, float], mass: float | None = None) -> np.ndarray:
        u = np.asarray(control, dtype=float).reshape(4)
        m = float(self.config.mass if mass is None else mass)
        dt = self.config.dt
        x = self.state

        k1 = self._f(x, u, m)
        k2 = self._f(x + 0.5 * dt * k1, u, m)
        k3 = self._f(x + 0.5 * dt * k2, u, m)
        k4 = self._f(x + dt * k3, u, m)
        self.state = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return self.state.copy()

    def output_vector(self) -> np.ndarray:
        """
        Match the original helper usage where every even entry is the measured variable
        and every odd entry is the corresponding acceleration-like derivative term.
        """
        x = self.state
        u_zero = np.zeros(4, dtype=float)
        deriv = self._f(x, u_zero, self.config.mass)
        return np.array(
            [
                x[0], deriv[1],
                x[2], deriv[3],
                x[4], deriv[5],
                x[6], deriv[7],
                x[8], deriv[9],
                x[10], deriv[11],
            ],
            dtype=float,
        )

    def _f(self, state: np.ndarray, control: np.ndarray, mass: float) -> np.ndarray:
        x_dot = np.zeros_like(state, dtype=float)
        phi, phi_dot, theta, theta_dot, psi, psi_dot, z, z_dot, x_pos, x_dot_lin, y_pos, y_dot_lin = state[:12]
        thrust, u_phi, u_theta, u_psi = control

        ux = np.cos(phi) * np.sin(theta) * np.cos(psi) + np.sin(phi) * np.sin(psi)
        uy = np.cos(phi) * np.sin(theta) * np.sin(psi) - np.sin(phi) * np.cos(psi)

        disturbance_scale = float(self.config.disturbance_scale)
        d1 = d2 = d3 = 0.0
        if self.state_dim > 12:
            d1, d2, d3 = state[12], state[13], state[14]

        x_dot[0] = phi_dot
        x_dot[1] = theta_dot * psi_dot * self.a1 + self.config.jr * theta_dot + u_phi * self.b1 + disturbance_scale * d1
        x_dot[2] = theta_dot
        x_dot[3] = phi_dot * psi_dot * self.a2 - self.config.jr * phi_dot + u_theta * self.b2 + disturbance_scale * d2
        x_dot[4] = psi_dot
        x_dot[5] = phi_dot * theta_dot * self.a3 + u_psi * self.b3 + disturbance_scale * d3 * 5.0

        x_dot[6] = z_dot
        x_dot[7] = thrust / mass * (np.cos(0.0) * np.cos(theta)) - self.config.gravity
        x_dot[8] = x_dot_lin
        x_dot[9] = thrust / mass * ux
        x_dot[10] = y_dot_lin
        x_dot[11] = thrust / mass * uy

        if self.state_dim > 12:
            tau = float(self.config.disturbance_tau)
            rho = float(self.config.disturbance_rho)
            q_w = self.rng.random(3) - 0.5
            x_dot[12:] = -(1.0 / tau) * state[12:] + rho * q_w

        return x_dot
