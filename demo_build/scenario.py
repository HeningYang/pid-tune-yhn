from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from srail_env.plant import SecondOrderDelayPlantConfig


def _level_from_setpoint(value: float) -> str:
    if value <= 4.0:
        return "low"
    if value >= 10.0:
        return "high"
    return "mid"


def _point(
    *,
    bucket: str,
    profile: str,
    values: tuple[float, ...],
    switch_fractions: tuple[float, ...],
    delay_seconds: float,
    disturbance_std: float,
) -> dict:
    return {
        "scenario_bucket": bucket,
        "setpoint_profile": profile,
        "setpoint_values": tuple(float(v) for v in values),
        "switch_fractions": tuple(float(v) for v in switch_fractions),
        "setpoint": float(values[0]),
        "setpoint_level": _level_from_setpoint(float(values[0])),
        "delay_seconds": float(delay_seconds),
        "delay_level": "short" if delay_seconds < 9.0 else ("long" if delay_seconds > 11.0 else "mid"),
        "disturbance_std": float(disturbance_std),
        "disturbance_level": "clean" if disturbance_std <= 0.0 else ("strong" if disturbance_std >= 0.03 else "mild"),
    }


STANDARD_POINTS: tuple[dict, ...] = tuple(
    _point(
        bucket="standard",
        profile=f"constant_{_level_from_setpoint(float(setpoint))}",
        values=(float(setpoint),),
        switch_fractions=(),
        delay_seconds=delay_seconds,
        disturbance_std=disturbance_std,
    )
    for setpoint in (3.0, 7.5, 12.0)
    for delay_seconds in (8.0, 10.0, 12.0)
    for disturbance_std in (0.0, 0.01)
)

OPERATING_POINTS: tuple[dict, ...] = STANDARD_POINTS


@dataclass
class Scenario:
    numerator: float
    a2: float
    a1: float
    a0: float
    delay_seconds: float
    setpoint: float
    disturbance_std: float
    seed: int
    operating_point_id: int = 0
    setpoint_level: str = "mid"
    delay_level: str = "mid"
    disturbance_level: str = "clean"
    setpoint_profile: str = "constant_mid"
    scenario_bucket: str = "standard"
    setpoint_values: tuple[float, ...] = (7.5,)
    switch_fractions: tuple[float, ...] = ()


def sample_scenario(rng: np.random.Generator, seed: int, scenario_index: int | None = None) -> Scenario:
    if scenario_index is None:
        operating_point_id = int(rng.integers(0, len(OPERATING_POINTS)))
    else:
        operating_point_id = int(scenario_index) % len(OPERATING_POINTS)
    operating_point = OPERATING_POINTS[operating_point_id]
    return Scenario(
        numerator=float(rng.uniform(0.24, 0.36)),
        a2=float(rng.uniform(20.0, 30.0)),
        a1=float(rng.uniform(8.0, 12.0)),
        a0=float(rng.uniform(0.8, 1.2)),
        delay_seconds=float(operating_point["delay_seconds"]),
        setpoint=float(operating_point["setpoint"]),
        disturbance_std=float(operating_point["disturbance_std"]),
        seed=int(seed),
        operating_point_id=operating_point_id,
        setpoint_level=str(operating_point["setpoint_level"]),
        delay_level=str(operating_point["delay_level"]),
        disturbance_level=str(operating_point["disturbance_level"]),
        setpoint_profile=str(operating_point["setpoint_profile"]),
        scenario_bucket=str(operating_point["scenario_bucket"]),
        setpoint_values=tuple(float(v) for v in operating_point["setpoint_values"]),
        switch_fractions=tuple(float(v) for v in operating_point["switch_fractions"]),
    )


def build_setpoint_schedule_from_scenario(scenario: Scenario, n_steps: int) -> np.ndarray:
    values = tuple(float(v) for v in scenario.setpoint_values)
    fractions = tuple(float(v) for v in scenario.switch_fractions)
    if len(values) == 0:
        raise ValueError("Scenario must define at least one setpoint value.")
    profile = np.full(int(n_steps), float(values[0]), dtype=np.float32)
    for fraction, value in zip(fractions, values[1:]):
        switch_step = int(np.clip(round(float(fraction) * int(n_steps)), 0, int(n_steps)))
        profile[switch_step:] = float(value)
    return profile


def build_plant_config_from_scenario(
    scenario: Scenario,
    dt: float = 0.1,
) -> SecondOrderDelayPlantConfig:
    return SecondOrderDelayPlantConfig(
        dt=float(dt),
        delay_seconds=float(scenario.delay_seconds),
        numerator=float(scenario.numerator),
        a2=float(scenario.a2),
        a1=float(scenario.a1),
        a0=float(scenario.a0),
        y0=0.0,
        ydot0=0.0,
    )
