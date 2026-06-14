from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DemoTransition:
    state: np.ndarray
    action: np.ndarray
    next_state: np.ndarray
    reward: float
    done: bool
    scenario_id: int
    candidate_rank: int
    safe: bool
    mse: float
    ise: float
    iae: float
    overshoot: float
    terminal_error: float
    coherence: float | None = None
    ms: float | None = None
    mt: float | None = None
    window_index: int = 0
    source: str | None = None
    style_label: str = "balanced"
    operating_point_id: int = 0
    setpoint: float = 0.0
    delay_seconds: float = 0.0
    disturbance_std: float = 0.0
    numerator: float = 0.0
    a2: float = 0.0
    a1: float = 0.0
    a0: float = 0.0
    setpoint_level: str = "mid"
    delay_level: str = "mid"
    disturbance_level: str = "clean"
    setpoint_profile: str = "constant_mid"
    scenario_bucket: str = "reference_focused"
    setpoint_values: tuple[float, ...] = (0.0,)
    switch_fractions: tuple[float, ...] = ()
