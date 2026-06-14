from __future__ import annotations

from dataclasses import asdict

import numpy as np

from .config import PIDTuningEnvConfig, RewardMode
from .pid import PIDConfig, PIDController
from .plant import SecondOrderDelayPlant, SecondOrderDelayPlantConfig


class PIDTuningEnv:
    """
    Reproduction-oriented environment for the paper's second-order delayed PID tuning task.

    Design choice:
    one outer `step(action)` means:
    - clip the action to PID gain ranges
    - reset the plant to the common initial condition
    - run one full closed-loop rollout with fixed PID gains
    - return the rollout-derived state, reward, done flag, and diagnostics
    """

    def __init__(self, config: PIDTuningEnvConfig):
        self.config = config
        self.plant = SecondOrderDelayPlant(
            SecondOrderDelayPlantConfig(
                dt=config.dt,
                delay_seconds=config.delay_seconds,
                numerator=config.plant_num,
                a2=config.plant_den_a2,
                a1=config.plant_den_a1,
                a0=config.plant_den_a0,
                y0=config.y0,
                ydot0=config.ydot0,
            )
        )
        self.pid = PIDController(
            PIDConfig(
                dt=config.dt,
                u_min=config.u_min,
                u_max=config.u_max,
                i_min=config.i_min,
                i_max=config.i_max,
                derivative_on_measurement=True,
            )
        )
        self.last_observation = self._zero_observation()

    @property
    def action_low(self) -> np.ndarray:
        return np.array(
            [self.config.kp_range[0], self.config.ki_range[0], self.config.kd_range[0]],
            dtype=np.float32,
        )

    @property
    def action_high(self) -> np.ndarray:
        return np.array(
            [self.config.kp_range[1], self.config.ki_range[1], self.config.kd_range[1]],
            dtype=np.float32,
        )

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            np.random.seed(seed)
        self.plant.reset(y0=self.config.y0, ydot0=self.config.ydot0, u0=self.config.u0)
        self.pid.reset()
        self.last_observation = self._zero_observation()
        return self.last_observation.copy(), {"config": asdict(self.config)}

    def step(self, action: np.ndarray | list[float] | tuple[float, float, float]):
        gains = self._clip_action(action)
        rollout = self._run_closed_loop_rollout(gains)
        observation = self._build_observation(rollout)
        reward = self._compute_reward(rollout)
        done = bool(abs(rollout["final_error"]) < self.config.done_error_threshold)

        info = {
            "gains": gains,
            "mae": rollout["mae"],
            "mse": rollout["mse"],
            "ise": rollout["ise"],
            "iae": rollout["iae"],
            "terminal_error": rollout["final_error"],
            "overshoot": rollout["overshoot"],
            "max_abs_u": rollout["max_abs_u"],
            "setpoint": self.config.setpoint,
            "reward_mode": self.config.reward_mode.value,
            "trajectories": {
                "t": rollout["t"],
                "u": rollout["u"],
                "y": rollout["y"],
                "e": rollout["e"],
                "r": rollout["r"],
            },
        }
        self.last_observation = observation
        return observation.copy(), float(reward), done, False, info

    def _clip_action(self, action) -> tuple[float, float, float]:
        a = np.asarray(action, dtype=float).reshape(3)
        clipped = np.clip(a, self.action_low.astype(float), self.action_high.astype(float))
        return float(clipped[0]), float(clipped[1]), float(clipped[2])

    def _run_closed_loop_rollout(self, gains: tuple[float, float, float]) -> dict:
        self.plant.reset(y0=self.config.y0, ydot0=self.config.ydot0, u0=self.config.u0)
        self.pid.reset()

        n = self.config.episode_length
        dt = self.config.dt
        r_value = float(self.config.setpoint)

        t = np.arange(n, dtype=float) * dt
        r = np.full(n, r_value, dtype=np.float32)
        u = np.zeros(n, dtype=np.float32)
        y = np.zeros(n, dtype=np.float32)
        e = np.zeros(n, dtype=np.float32)

        current_y = float(self.config.y0)
        for k in range(n):
            current_error = r_value - current_y
            current_u = self.pid.step(current_error, gains=gains, output=current_y)
            current_y = self.plant.step(current_u)

            u[k] = current_u
            y[k] = current_y
            e[k] = current_error

        final_error = float(r_value - y[-1])
        overshoot = float(max(0.0, np.max(y) - r_value))

        return {
            "t": t.astype(np.float32),
            "r": r,
            "u": u,
            "y": y,
            "e": e,
            "final_error": final_error,
            "mae": float(np.mean(np.abs(e))),
            "mse": float(np.mean(e**2)),
            "ise": float(np.sum(e**2)),
            "iae": float(np.sum(np.abs(e))),
            "overshoot": overshoot,
            "max_abs_u": float(np.max(np.abs(u))),
        }

    def _build_observation(self, rollout: dict) -> np.ndarray:
        if self.config.observation_mode == "flatten":
            return np.concatenate(
                [
                    rollout["u"].astype(np.float32),
                    rollout["y"].astype(np.float32),
                    np.array([self.config.setpoint], dtype=np.float32),
                ]
            )
        if self.config.observation_mode == "features":
            return np.array(
                [
                    rollout["mae"],
                    rollout["mse"],
                    rollout["ise"],
                    rollout["iae"],
                    rollout["overshoot"],
                    rollout["max_abs_u"],
                    rollout["final_error"],
                    float(np.mean(rollout["y"])),
                    float(np.std(rollout["y"])),
                    self.config.setpoint,
                ],
                dtype=np.float32,
            )
        raise ValueError(f"Unsupported observation_mode: {self.config.observation_mode}")

    def _compute_reward(self, rollout: dict) -> float:
        if self.config.reward_mode == RewardMode.PAPER_TERMINAL:
            return -(rollout["final_error"] ** 2)
        if self.config.reward_mode == RewardMode.MEAN_SQUARED:
            return -rollout["mse"]
        if self.config.reward_mode == RewardMode.SUM_SQUARED:
            return -rollout["ise"]
        raise ValueError(f"Unsupported reward_mode: {self.config.reward_mode}")

    def _zero_observation(self) -> np.ndarray:
        if self.config.observation_mode == "flatten":
            return np.concatenate(
                [
                    np.zeros(self.config.episode_length, dtype=np.float32),
                    np.zeros(self.config.episode_length, dtype=np.float32),
                    np.array([self.config.setpoint], dtype=np.float32),
                ]
            )
        if self.config.observation_mode == "features":
            return np.zeros(10, dtype=np.float32)
        raise ValueError(f"Unsupported observation_mode: {self.config.observation_mode}")

