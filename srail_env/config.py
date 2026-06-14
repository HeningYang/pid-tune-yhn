from dataclasses import dataclass
from enum import Enum


class RewardMode(str, Enum):
    PAPER_TERMINAL = "paper_terminal"
    MEAN_SQUARED = "mean_squared"
    SUM_SQUARED = "sum_squared"


@dataclass
class PIDTuningEnvConfig:
    dt: float = 0.1
    episode_length: int = 300
    setpoint: float = 7.5
    done_error_threshold: float = 1e-3

    kp_range: tuple[float, float] = (0.0, 15.0)
    ki_range: tuple[float, float] = (0.0, 15.0)
    kd_range: tuple[float, float] = (0.0, 10.0)

    u_min: float | None = None
    u_max: float | None = None
    i_min: float | None = None
    i_max: float | None = None

    delay_seconds: float = 10.0
    plant_num: float = 0.3
    plant_den_a2: float = 25.0
    plant_den_a1: float = 10.0
    plant_den_a0: float = 1.0

    y0: float = 0.0
    ydot0: float = 0.0
    u0: float = 0.0

    observation_mode: str = "flatten"
    reward_mode: RewardMode = RewardMode.PAPER_TERMINAL

