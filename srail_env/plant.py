from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class SecondOrderDelayPlantConfig:
    dt: float = 0.1
    delay_seconds: float = 10.0
    numerator: float = 0.3
    a2: float = 25.0
    a1: float = 10.0
    a0: float = 1.0
    y0: float = 0.0
    ydot0: float = 0.0


class SecondOrderDelayPlant:
    """
    Continuous-time plant:

        G(s) = numerator / (a2 * s^2 + a1 * s + a0) * exp(-delay_seconds * s)

    State realization:

        x1 = y
        x2 = y_dot

        x1_dot = x2
        x2_dot = -(a0/a2) * x1 - (a1/a2) * x2 + (numerator/a2) * u_delay
    """

    def __init__(self, config: SecondOrderDelayPlantConfig):
        self.config = config
        if config.dt <= 0:
            raise ValueError("dt must be positive")
        if config.a2 <= 0:
            raise ValueError("a2 must be positive")
        if config.delay_seconds < 0:
            raise ValueError("delay_seconds must be non-negative")

        self.delay_steps = max(0, int(round(config.delay_seconds / config.dt))) # 因为程序是离散运行的，所以必须把连续时滞 delay_seconds 转成“延迟多少个 step”。
        self.u_queue = deque([0.0] * self.delay_steps, maxlen=self.delay_steps) if self.delay_steps > 0 else None   #如果存在延迟，那么你现在输入的 u 不能立刻作用到系统，所以必须先“存起来”。
        self.state = np.array([config.y0, config.ydot0], dtype=float) #	•	当前输出值 y当前输出速度 ydot

        self.A = np.array(
            [[0.0, 1.0], [-(config.a0 / config.a2), -(config.a1 / config.a2)]],
            dtype=float,
        )
        self.B = np.array([0.0, config.numerator / config.a2], dtype=float)

    def reset(self, y0: float | None = None, ydot0: float | None = None, u0: float = 0.0) -> float:
        self.state[:] = [
            self.config.y0 if y0 is None else float(y0),
            self.config.ydot0 if ydot0 is None else float(ydot0),
        ]
        self.u_queue = deque([float(u0)] * self.delay_steps, maxlen=self.delay_steps) if self.delay_steps > 0 else None
        return float(self.state[0])

    def _f(self, x: np.ndarray, delayed_u: float) -> np.ndarray:
        return self.A @ x + self.B * float(delayed_u)#这里返回当前输出值 y。

    @property
    def y(self) -> float:
        return float(self.state[0])

    @property
    def ydot(self) -> float:
        return float(self.state[1])

    def step(self, u: float) -> float:
        delayed_u = self._push_and_get_delayed_input(float(u))
        dt = self.config.dt
        x = self.state

        # Zero-order hold on delayed_u over one sampling interval.
        # RK4 integration for the continuous-time plant dynamics.
        k1 = self._f(x, delayed_u)
        k2 = self._f(x + 0.5 * dt * k1, delayed_u)
        k3 = self._f(x + 0.5 * dt * k2, delayed_u)
        k4 = self._f(x + dt * k3, delayed_u)
        self.state = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return float(self.state[0]) #这里返回更新后的输出值，也就是当前时刻新的系统输出。

    def _push_and_get_delayed_input(self, u: float) -> float:
        if self.delay_steps <= 0:
            return u
        # Read the oldest buffered input first, then push the current input.
        # This preserves an exact N-step delay under the step-and-integrate convention.
        delayed_u = float(self.u_queue[0])
        self.u_queue.append(float(u))
        return delayed_u
