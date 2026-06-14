from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class FourthOrderFlexibleDelayPlantConfig:
    dt: float = 0.1
    delay_seconds: float = 1.0

    # Low-frequency main response:
    # G_low(s) = numerator / (a2*s^2 + a1*s + a0)
    numerator: float = 0.3
    a2: float = 25.0
    a1: float = 10.0
    a0: float = 1.0

    # Higher-frequency lightly damped flexible mode:
    # G_flex(s) = flex_omega^2 / (s^2 + 2*zeta*omega*s + omega^2)
    flex_omega: float = 1.4
    flex_zeta: float = 0.12

    y0: float = 0.0
    ydot0: float = 0.0
    low_y0: float | None = None
    low_ydot0: float = 0.0


class FourthOrderFlexibleDelayPlant:
    """
    Cascade plant used as a lightweight fourth-order bridge case:

        u -> low-frequency second-order response -> flexible second-order mode -> y

    with an input delay. The DC gain is numerator / a0 because the flexible
    mode has unit DC gain.
    """

    def __init__(self, config: FourthOrderFlexibleDelayPlantConfig):
        self.config = config
        if config.dt <= 0:
            raise ValueError("dt must be positive")
        if config.a2 <= 0:
            raise ValueError("a2 must be positive")
        if config.a0 <= 0:
            raise ValueError("a0 must be positive")
        if config.delay_seconds < 0:
            raise ValueError("delay_seconds must be non-negative")
        if config.flex_omega <= 0:
            raise ValueError("flex_omega must be positive")
        if config.flex_zeta <= 0:
            raise ValueError("flex_zeta must be positive")

        self.delay_steps = max(0, int(round(config.delay_seconds / config.dt)))
        self.u_queue = deque([0.0] * self.delay_steps, maxlen=self.delay_steps) if self.delay_steps > 0 else None
        self.state = np.zeros(4, dtype=float)
        self._set_effective_matrices()
        self.reset()

    def _set_effective_matrices(self) -> None:
        cfg = self.config
        self.A_low = np.array(
            [[0.0, 1.0], [-(cfg.a0 / cfg.a2), -(cfg.a1 / cfg.a2)]],
            dtype=float,
        )
        self.B_low = np.array([0.0, cfg.numerator / cfg.a2], dtype=float)

    def reset(
        self,
        y0: float | None = None,
        ydot0: float | None = None,
        u0: float = 0.0,
        low_y0: float | None = None,
        low_ydot0: float | None = None,
    ) -> float:
        output_y0 = self.config.y0 if y0 is None else float(y0)
        output_ydot0 = self.config.ydot0 if ydot0 is None else float(ydot0)
        low_y = self.config.low_y0 if low_y0 is None else float(low_y0)
        if low_y is None:
            low_y = output_y0
        low_ydot = self.config.low_ydot0 if low_ydot0 is None else float(low_ydot0)
        self.state[:] = [float(low_y), float(low_ydot), float(output_y0), float(output_ydot0)]
        self.u_queue = deque([float(u0)] * self.delay_steps, maxlen=self.delay_steps) if self.delay_steps > 0 else None
        self._set_effective_matrices()
        return float(self.state[2])

    @property
    def low_y(self) -> float:
        return float(self.state[0])

    @property
    def low_ydot(self) -> float:
        return float(self.state[1])

    @property
    def y(self) -> float:
        return float(self.state[2])

    @property
    def ydot(self) -> float:
        return float(self.state[3])

    def _f(self, x: np.ndarray, delayed_u: float) -> np.ndarray:
        low_state = x[:2]
        flex_y = float(x[2])
        flex_ydot = float(x[3])

        low_dot = self.A_low @ low_state + self.B_low * float(delayed_u)
        omega = float(self.config.flex_omega)
        zeta = float(self.config.flex_zeta)
        flex_dot = np.array(
            [
                flex_ydot,
                omega**2 * float(low_state[0]) - omega**2 * flex_y - 2.0 * zeta * omega * flex_ydot,
            ],
            dtype=float,
        )
        return np.asarray([low_dot[0], low_dot[1], flex_dot[0], flex_dot[1]], dtype=float)

    def step(self, u: float) -> float:
        delayed_u = self._push_and_get_delayed_input(float(u))
        dt = float(self.config.dt)
        x = self.state

        k1 = self._f(x, delayed_u)
        k2 = self._f(x + 0.5 * dt * k1, delayed_u)
        k3 = self._f(x + 0.5 * dt * k2, delayed_u)
        k4 = self._f(x + dt * k3, delayed_u)
        self.state = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return float(self.state[2])

    def _push_and_get_delayed_input(self, u: float) -> float:
        if self.delay_steps <= 0:
            return float(u)
        delayed_u = float(self.u_queue[0])
        self.u_queue.append(float(u))
        return delayed_u
