from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PIDConfig:
    dt: float = 0.1
    u_min: float | None = None
    u_max: float | None = None
    i_min: float | None = None
    i_max: float | None = None
    derivative_on_measurement: bool = True #是否对测量值做微分，而不是对误差做微分


class PIDController:
    """Basic PID with optional saturation and derivative-on-measurement."""

    def __init__(self, config: PIDConfig):
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0#积分累积量
        self.prev_error = 0.0#上一时刻误差
        self.prev_output = 0.0#上时刻系统输出
        self.has_prev = False

    def step(self, error: float, gains: tuple[float, float, float], output: float | None = None) -> float:
        kp, ki, kd = float(gains[0]), float(gains[1]), float(gains[2])#把输入 tuple 解析成三个浮点数
        dt = self.config.dt

        self.integral += float(error) * dt
        if self.config.i_min is not None:
            self.integral = max(self.config.i_min, self.integral)
        if self.config.i_max is not None:
            self.integral = min(self.config.i_max, self.integral)

        if not self.has_prev:
            d_error = 0.0
            d_output = 0.0
            self.has_prev = True
        else:
            d_error = (float(error) - self.prev_error) / dt #对误差微分
            d_output = 0.0 if output is None else (float(output) - self.prev_output) / dt #对测量值微分

        if self.config.derivative_on_measurement and output is not None:
            derivative_term = -kd * d_output
        else:
            derivative_term = kd * d_error

        u = kp * float(error) + ki * self.integral + derivative_term #计算控制输出

        if self.config.u_min is not None:
            u = max(self.config.u_min, u)
        if self.config.u_max is not None:
            u = min(self.config.u_max, u)

        self.prev_error = float(error)
        if output is not None:
            self.prev_output = float(output)
        return float(u)

