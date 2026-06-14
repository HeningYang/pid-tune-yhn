from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from srail_env.pid import PIDConfig, PIDController


@dataclass
class CascadePIDGains:
    kp_x: float = 7.0 * np.pi / 180.0
    ki_x: float = 0.0
    kd_x: float = 7.0 * np.pi / 180.0
    kp_y: float = 7.0 * np.pi / 180.0
    ki_y: float = 0.0
    kd_y: float = 7.0 * np.pi / 180.0
    kp_z: float = 15.0
    ki_z: float = 2.0
    kd_z: float = 15.0
    kp_phi: float = 0.5
    ki_phi: float = 0.0
    kd_phi: float = 0.2
    kp_theta: float = 0.5
    ki_theta: float = 0.0
    kd_theta: float = 0.2
    kp_psi: float = 3.0
    ki_psi: float = 0.0
    kd_psi: float = 0.3


@dataclass
class CascadePIDConfig:
    dt: float = 0.01
    thrust_min: float | None = None
    thrust_max: float | None = None
    torque_min: float | None = None
    torque_max: float | None = None
    integral_limit_inner: float | None = None
    integral_limit_outer: float | None = None
    attitude_command_limit_rad: float | None = np.deg2rad(30.0)


class QuadcopterCascadePIDController:
    def __init__(self, config: CascadePIDConfig):
        self.config = config
        self.pid_x = PIDController(PIDConfig(dt=config.dt, i_min=_neg(config.integral_limit_outer), i_max=config.integral_limit_outer))
        self.pid_y = PIDController(PIDConfig(dt=config.dt, i_min=_neg(config.integral_limit_outer), i_max=config.integral_limit_outer))
        self.pid_z = PIDController(PIDConfig(dt=config.dt, u_min=config.thrust_min, u_max=config.thrust_max, i_min=_neg(config.integral_limit_inner), i_max=config.integral_limit_inner))
        self.pid_phi = PIDController(PIDConfig(dt=config.dt, u_min=config.torque_min, u_max=config.torque_max, i_min=_neg(config.integral_limit_inner), i_max=config.integral_limit_inner))
        self.pid_theta = PIDController(PIDConfig(dt=config.dt, u_min=config.torque_min, u_max=config.torque_max, i_min=_neg(config.integral_limit_inner), i_max=config.integral_limit_inner))
        self.pid_psi = PIDController(PIDConfig(dt=config.dt, u_min=config.torque_min, u_max=config.torque_max, i_min=_neg(config.integral_limit_inner), i_max=config.integral_limit_inner))

    def reset(self) -> None:
        self.pid_x.reset()
        self.pid_y.reset()
        self.pid_z.reset()
        self.pid_phi.reset()
        self.pid_theta.reset()
        self.pid_psi.reset()

    def step(self, state: np.ndarray, desired: np.ndarray, gains: CascadePIDGains) -> tuple[np.ndarray, dict]:
        phi, phi_dot, theta, theta_dot, psi, psi_dot, z, z_dot, x_pos, x_dot_lin, y_pos, y_dot_lin = np.asarray(state[:12], dtype=float)
        desired = np.asarray(desired[:12], dtype=float)

        ep_x = float(desired[8] - x_pos)
        ep_y = float(desired[10] - y_pos)
        theta_cmd = self.pid_x.step(ep_x, gains=(gains.kp_x, gains.ki_x, gains.kd_x), output=x_pos)
        phi_cmd = -self.pid_y.step(ep_y, gains=(gains.kp_y, gains.ki_y, gains.kd_y), output=y_pos)
        phi_cmd = self._clip_attitude_cmd(phi_cmd)
        theta_cmd = self._clip_attitude_cmd(theta_cmd)

        thrust = self.pid_z.step(float(desired[6] - z), gains=(gains.kp_z, gains.ki_z, gains.kd_z), output=z)
        torque_phi = self.pid_phi.step(float(phi_cmd - phi), gains=(gains.kp_phi, gains.ki_phi, gains.kd_phi), output=phi)
        torque_theta = self.pid_theta.step(float(theta_cmd - theta), gains=(gains.kp_theta, gains.ki_theta, gains.kd_theta), output=theta)
        torque_psi = self.pid_psi.step(float(desired[4] - psi), gains=(gains.kp_psi, gains.ki_psi, gains.kd_psi), output=psi)

        control = np.array([thrust, torque_phi, torque_theta, torque_psi], dtype=float)
        aux = {
            "phi_cmd": float(phi_cmd),
            "theta_cmd": float(theta_cmd),
            "ep_x": float(ep_x),
            "ep_y": float(ep_y),
        }
        return control, aux

    def _clip_attitude_cmd(self, value: float) -> float:
        limit = self.config.attitude_command_limit_rad
        if limit is None:
            return float(value)
        return float(np.clip(value, -abs(limit), abs(limit)))


def _neg(limit: float | None) -> float | None:
    if limit is None:
        return None
    return -abs(float(limit))
