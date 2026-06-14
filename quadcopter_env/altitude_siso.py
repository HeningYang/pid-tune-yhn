from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class AltitudeSISOConfig:
    dt: float = 0.02
    mass: float = 0.65
    gravity: float = 9.81
    motor_tau: float = 0.16
    thrust_efficiency: float = 1.0
    velocity_damping: float = 0.18
    command_delay_seconds: float = 0.06
    thrust_min: float = 0.0
    thrust_max: float = 18.0
    z0: float = 0.0
    v0: float = 0.0


class AltitudeSISOPlant:
    """
    Minimal quadcopter altitude channel.

    The controller input is a thrust increment around the nominal hover thrust:

        T_cmd = m_nominal * g + u_delta

    The plant includes motor lag, command delay, thrust efficiency, vertical
    drag, mass variation, and external vertical acceleration disturbance.
    """

    def __init__(self, config: AltitudeSISOConfig):
        self.config = config
        if config.dt <= 0.0:
            raise ValueError("dt must be positive")
        if config.mass <= 0.0:
            raise ValueError("mass must be positive")
        if config.motor_tau <= 0.0:
            raise ValueError("motor_tau must be positive")
        if config.thrust_max <= config.thrust_min:
            raise ValueError("thrust_max must exceed thrust_min")
        if config.command_delay_seconds < 0.0:
            raise ValueError("command_delay_seconds must be non-negative")

        self.nominal_hover_thrust = float(config.mass * config.gravity)
        self.delay_steps = max(0, int(round(config.command_delay_seconds / config.dt)))
        self.command_queue = (
            deque([self.nominal_hover_thrust] * self.delay_steps, maxlen=self.delay_steps)
            if self.delay_steps > 0
            else None
        )
        self.state = np.zeros(3, dtype=float)
        self.reset()

    def reset(
        self,
        *,
        z0: float | None = None,
        v0: float | None = None,
        thrust0: float | None = None,
    ) -> float:
        z = self.config.z0 if z0 is None else float(z0)
        v = self.config.v0 if v0 is None else float(v0)
        thrust = self.nominal_hover_thrust if thrust0 is None else float(thrust0)
        thrust = float(np.clip(thrust, self.config.thrust_min, self.config.thrust_max))
        self.state[:] = [z, v, thrust]
        self.command_queue = (
            deque([thrust] * self.delay_steps, maxlen=self.delay_steps)
            if self.delay_steps > 0
            else None
        )
        return float(self.state[0])

    @property
    def z(self) -> float:
        return float(self.state[0])

    @property
    def v(self) -> float:
        return float(self.state[1])

    @property
    def thrust(self) -> float:
        return float(self.state[2])

    def step(
        self,
        u_delta: float,
        *,
        mass: float | None = None,
        thrust_efficiency: float | None = None,
        vertical_disturbance_acc: float = 0.0,
    ) -> float:
        total_cmd = self.nominal_hover_thrust + float(u_delta)
        total_cmd = float(np.clip(total_cmd, self.config.thrust_min, self.config.thrust_max))
        delayed_cmd = self._push_and_get_delayed_command(total_cmd)

        m = float(self.config.mass if mass is None else mass)
        eta = float(self.config.thrust_efficiency if thrust_efficiency is None else thrust_efficiency)
        if m <= 0.0:
            raise ValueError("mass must be positive")
        dt = float(self.config.dt)
        x = self.state

        k1 = self._f(x, delayed_cmd, mass=m, eta=eta, disturbance=float(vertical_disturbance_acc))
        k2 = self._f(x + 0.5 * dt * k1, delayed_cmd, mass=m, eta=eta, disturbance=float(vertical_disturbance_acc))
        k3 = self._f(x + 0.5 * dt * k2, delayed_cmd, mass=m, eta=eta, disturbance=float(vertical_disturbance_acc))
        k4 = self._f(x + dt * k3, delayed_cmd, mass=m, eta=eta, disturbance=float(vertical_disturbance_acc))
        self.state = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return float(self.state[0])

    def _f(self, x: np.ndarray, delayed_cmd: float, *, mass: float, eta: float, disturbance: float) -> np.ndarray:
        z, v, thrust = (float(x[0]), float(x[1]), float(x[2]))
        thrust_dot = (float(delayed_cmd) - thrust) / float(self.config.motor_tau)
        z_dot = v
        v_dot = (
            eta * thrust / mass
            - float(self.config.gravity)
            - float(self.config.velocity_damping) * v
            + float(disturbance)
        )
        return np.asarray([z_dot, v_dot, thrust_dot], dtype=float)

    def _push_and_get_delayed_command(self, command: float) -> float:
        if self.delay_steps <= 0:
            return float(command)
        delayed = float(self.command_queue[0])
        self.command_queue.append(float(command))
        return delayed
