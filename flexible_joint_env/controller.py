from dataclasses import dataclass
import numpy as np


@dataclass
class PIDGains:
    kp: float = 20.0
    ki: float = 0.0
    kd: float = 1.0


@dataclass
class PIDConfig:
    dt: float = 0.001
    u_min: float = -20.0
    u_max: float = 20.0
    integral_limit: float = 10.0


class PIDController:
    def __init__(self, config: PIDConfig | None = None):
        self.config = config or PIDConfig()
        self.integral = 0.0
        self.prev_error = 0.0
        self.has_prev = False

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = 0.0
        self.has_prev = False

    def step(self, error: float, gains: PIDGains) -> float:
        dt = self.config.dt

        self.integral += error * dt
        self.integral = float(np.clip(
            self.integral,
            -self.config.integral_limit,
            self.config.integral_limit,
        ))

        if self.has_prev:
            derivative = (error - self.prev_error) / dt
        else:
            derivative = 0.0
            self.has_prev = True
        self.prev_error = error

        u = gains.kp * error + gains.ki * self.integral + gains.kd * derivative
        return float(np.clip(u, self.config.u_min, self.config.u_max))


@dataclass
class LoadAnglePIDConfig:
    dt: float = 0.001
    u_min: float = -2.0
    u_max: float = 2.0
    integral_limit: float = 0.5
    use_gravity_feedforward: bool = False


class LoadAnglePIDController:
    """
    Model-free SISO flexible-joint PID controller.

    Input: motor torque.
    Output: load/link angle theta_l.

    The derivative term is applied to the measured load angular velocity, which
    avoids derivative kick from reference changes and gives direct damping to
    the flexible load mode. The controller does not use plant parameters.
    """

    def __init__(self, config: LoadAnglePIDConfig | None = None):
        self.config = config or LoadAnglePIDConfig()
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0

    def step(
        self,
        *,
        reference: float,
        measured_theta_l: float,
        measured_theta_l_dot: float,
        gains: PIDGains,
    ) -> tuple[float, dict]:
        error = float(reference) - float(measured_theta_l)

        self.integral += error * self.config.dt
        self.integral = float(
            np.clip(
                self.integral,
                -abs(self.config.integral_limit),
                abs(self.config.integral_limit),
            )
        )

        u_ff = 0.0
        u_pid = gains.kp * error + gains.ki * self.integral - gains.kd * float(measured_theta_l_dot)
        u_unsat = float(u_ff + u_pid)
        u = float(np.clip(u_unsat, self.config.u_min, self.config.u_max))

        return u, {
            "error": error,
            "integral": float(self.integral),
            "u_ff": float(u_ff),
            "u_pid": float(u_pid),
            "u_unsat": float(u_unsat),
            "saturated": bool(abs(u - u_unsat) > 1e-12),
        }


class LoadAngleGravityPIDController(LoadAnglePIDController):
    """
    Optional model-feedforward variant kept for controlled ablation only.

    The main experiments should prefer LoadAnglePIDController so that PID
    design does not depend on the plant gravity parameter.
    """

    def step(
        self,
        *,
        reference: float,
        measured_theta_l: float,
        measured_theta_l_dot: float,
        gains: PIDGains,
        m0gl: float,
    ) -> tuple[float, dict]:
        error = float(reference) - float(measured_theta_l)

        self.integral += error * self.config.dt
        self.integral = float(
            np.clip(
                self.integral,
                -abs(self.config.integral_limit),
                abs(self.config.integral_limit),
            )
        )

        u_ff = float(m0gl) * np.sin(float(reference)) if self.config.use_gravity_feedforward else 0.0
        u_pid = gains.kp * error + gains.ki * self.integral - gains.kd * float(measured_theta_l_dot)
        u_unsat = float(u_ff + u_pid)
        u = float(np.clip(u_unsat, self.config.u_min, self.config.u_max))

        return u, {
            "error": error,
            "integral": float(self.integral),
            "u_ff": float(u_ff),
            "u_pid": float(u_pid),
            "u_unsat": float(u_unsat),
            "saturated": bool(abs(u - u_unsat) > 1e-12),
        }
