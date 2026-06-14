from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from srail_env.pid import PIDConfig

from .buffer import DemoBuffer
from .frequency_candidates import generate_frequency_candidates, identify_frequency_response
from .identification import RelayIdentificationConfig, rollout_with_relay_identification
from .rollout import (
    is_safe_rollout,
    reward_from_rollout,
    rollout_with_pid,
    slice_rollout_window,
    summarize_window_state,
)
from .scenario import build_plant_config_from_scenario, build_setpoint_schedule_from_scenario, sample_scenario
from .transition import DemoTransition


@dataclass
class GeneratorConfig:
    dt: float = 0.1
    identification_steps: int = 2000
    identification_max_steps: int = 4000
    evaluation_steps: int = 250
    window_steps: int = 80
    window_stride: int = 40
    num_scenarios: int = 10
    num_candidates: int = 3
    candidates_per_style: int = 1
    baseline_gains: tuple[float, float, float] = (4.0, 0.8, 1.2)
    kp_range: tuple[float, float] = (0.0, 15.0)
    ki_range: tuple[float, float] = (0.0, 15.0)
    kd_range: tuple[float, float] = (0.0, 10.0)
    u_min: float | None = -50.0
    u_max: float | None = 50.0
    i_min: float | None = None
    i_max: float | None = None
    warmup_probe_amplitude: float = 1.2
    warmup_probe_freqs_hz: tuple[float, ...] = (0.25, 0.4, 0.7, 1.0, 1.4, 1.8)
    frf_nperseg: int = 128
    coherence_threshold: float = 0.3
    frf_w_min: float = 1.5
    frf_w_max: float = 12.0
    frequency_point_multipliers: tuple[float, ...] = (0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.2, 4.0, 5.0, 6.5, 8.0)
    pid_filter_n: float = 20.0
    su_templates: tuple[tuple[str, float, float], ...] = (
        ("conservative", 2.6, 1.05),
        ("balanced", 5.5, 0.55),
        ("aggressive", 16.0, 0.16),
    )
    relay_amplitude: float = 6.0
    relay_hysteresis: float = 0.2
    relay_integrator_gain: float = 0.25
    relay_gain_margin: float = 1.2
    identification_search_gain_margins: tuple[float, ...] = (1.2, 1.8, 2.5)
    identification_search_hysteresis: tuple[float, ...] = (0.05, 0.1, 0.2)
    identification_search_integrator_gains: tuple[float, ...] = (0.25, 0.5, 1.0)


def generate_transitions_for_scenario(
    scenario_id: int,
    rng: np.random.Generator,
    config: GeneratorConfig,
) -> list[DemoTransition]:
    scenario_seed = int(rng.integers(0, 2**31 - 1))
    scenario = sample_scenario(rng, seed=scenario_seed, scenario_index=scenario_id)
    plant_config = build_plant_config_from_scenario(scenario, dt=config.dt)
    eval_pid_config = PIDConfig(
        dt=config.dt,
        u_min=config.u_min,
        u_max=config.u_max,
        i_min=config.i_min,
        i_max=config.i_max,
        derivative_on_measurement=True,
    )
    identification_rollout, identification_result = _run_best_identification_attempt(
        scenario=scenario,
        plant_config=plant_config,
        config=config,
    )

    candidates = generate_frequency_candidates(
        identification_result=identification_result,
        baseline_gains=config.baseline_gains,
        rng=rng,
        candidates_per_style=config.candidates_per_style,
        kp_range=config.kp_range,
        ki_range=config.ki_range,
        kd_range=config.kd_range,
        pid_filter_n=config.pid_filter_n,
        su_templates=config.su_templates,
    )

    evaluation_schedule = build_setpoint_schedule_from_scenario(scenario, config.evaluation_steps)
    candidate_runs_by_style: dict[str, list[tuple[dict, dict]]] = {}
    for candidate_index, candidate in enumerate(candidates):
        gains = np.asarray(candidate["gains"], dtype=np.float32)
        eval_rollout = rollout_with_pid(
            plant_config=plant_config,
            pid_config=eval_pid_config,
            gains=gains,
            setpoint=scenario.setpoint,
            n_steps=config.evaluation_steps,
            disturbance_std=scenario.disturbance_std,
            setpoint_schedule=evaluation_schedule,
            y0=0.0,
            ydot0=0.0,
            u0=0.0,
            seed=scenario.seed + candidate_index + 1,
        )
        style_label = str(candidate.get("style_label", "balanced"))
        candidate_runs_by_style.setdefault(style_label, []).append((candidate, eval_rollout))

    transitions: list[DemoTransition] = []
    for style_label in _style_labels_from_templates(config.su_templates):
        style_runs = candidate_runs_by_style.get(style_label, [])
        style_runs.sort(
            key=lambda item: _style_time_domain_score(
                style_label=style_label,
                rollout=item[1],
                setpoint=float(scenario.setpoint),
                u_max=config.u_max,
            )
        )
        for style_rank, (candidate, eval_rollout) in enumerate(style_runs[: max(1, int(config.candidates_per_style))]):
            gains = np.asarray(candidate["gains"], dtype=np.float32)
            transitions.extend(
                _build_sliding_window_transitions(
                    eval_rollout=eval_rollout,
                    action=gains,
                    scenario=scenario,
                    scenario_id=scenario_id,
                    candidate_rank=style_rank,
                    pid_config=eval_pid_config,
                    setpoint=scenario.setpoint,
                    window_steps=config.window_steps,
                    window_stride=config.window_stride,
                    coherence=candidate.get("coherence"),
                    ms=candidate.get("ms"),
                    mt=candidate.get("mt"),
                    source=candidate.get("source"),
                    style_label=style_label,
                )
            )
    return transitions


def build_demo_buffer(
    config: GeneratorConfig,
    seed: int = 0,
) -> DemoBuffer:
    rng = np.random.default_rng(seed)
    buffer = DemoBuffer()
    for scenario_id in range(config.num_scenarios):
        buffer.extend(generate_transitions_for_scenario(scenario_id=scenario_id, rng=rng, config=config))
    return buffer


def _style_labels_from_templates(su_templates: tuple[tuple[str, float, float], ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(str(item[0]) for item in su_templates))


def _build_sliding_window_transitions(
    *,
    eval_rollout: dict,
    action: np.ndarray,
    scenario,
    scenario_id: int,
    candidate_rank: int,
    pid_config: PIDConfig,
    setpoint: float,
    window_steps: int,
    window_stride: int,
    coherence: float | None,
    ms: float | None,
    mt: float | None,
    source: str | None,
    style_label: str,
) -> list[DemoTransition]:
    total_steps = int(len(eval_rollout["y"]))
    transitions: list[DemoTransition] = []
    max_start = total_steps - int(window_steps) - int(window_stride)
    if max_start < 0:
        return transitions

    window_index = 0
    for start in range(0, max_start + 1, int(window_stride)):
        current_window = slice_rollout_window(eval_rollout, start=start, length=window_steps)
        next_window = slice_rollout_window(eval_rollout, start=start + window_stride, length=window_steps)
        transitions.append(
            DemoTransition(
                state=summarize_window_state(current_window),
                action=np.asarray(action, dtype=np.float32),
                next_state=summarize_window_state(next_window),
                reward=reward_from_rollout(current_window),
                done=False,
                scenario_id=scenario_id,
                candidate_rank=candidate_rank,
                safe=is_safe_rollout(
                    current_window,
                    pid_config=pid_config,
                    setpoint=float(np.max(np.abs(np.asarray(current_window["r"], dtype=np.float32)))),
                ),
                mse=current_window["mse"],
                ise=current_window["ise"],
                iae=current_window["iae"],
                overshoot=current_window["overshoot"],
                terminal_error=current_window["terminal_error"],
                coherence=coherence,
                ms=ms,
                mt=mt,
                window_index=window_index,
                source=source,
                style_label=style_label,
                operating_point_id=int(scenario.operating_point_id),
                setpoint=float(scenario.setpoint),
                delay_seconds=float(scenario.delay_seconds),
                disturbance_std=float(scenario.disturbance_std),
                numerator=float(scenario.numerator),
                a2=float(scenario.a2),
                a1=float(scenario.a1),
                a0=float(scenario.a0),
                setpoint_level=str(scenario.setpoint_level),
                delay_level=str(scenario.delay_level),
                disturbance_level=str(scenario.disturbance_level),
                setpoint_profile=str(scenario.setpoint_profile),
                scenario_bucket=str(scenario.scenario_bucket),
                setpoint_values=tuple(float(v) for v in scenario.setpoint_values),
                switch_fractions=tuple(float(v) for v in scenario.switch_fractions),
            )
        )
        window_index += 1
    return transitions


def _time_domain_score(rollout: dict) -> float:
    return float(
        1.0 * float(rollout["mse"])
        + 0.8 * float(rollout["overshoot"])
        + 0.5 * abs(float(rollout["terminal_error"]))
    )


def _style_time_domain_score(
    *,
    style_label: str,
    rollout: dict,
    setpoint: float,
    u_max: float | None,
) -> float:
    mse = float(rollout["mse"])
    iae = float(rollout["iae"])
    overshoot = float(rollout["overshoot"])
    terminal_error = abs(float(rollout["terminal_error"]))
    max_abs_u = float(rollout.get("max_abs_u", 0.0))
    r = np.asarray(rollout.get("r", []), dtype=float)
    target_scale = max(abs(float(r[-1])) if len(r) else abs(float(setpoint)), 1.0)
    effort_ratio = 0.0 if u_max is None else max_abs_u / max(abs(float(u_max)), 1e-6)
    early_iae = _early_window_iae(rollout, ratio=0.30, after_last_switch=True)
    settling_norm = _normalized_settling_time(rollout, tolerance_ratio=0.05)
    oscillation = _oscillation_index(rollout)
    sat_ratio = _saturation_ratio(rollout, u_max=u_max)

    if style_label == "conservative":
        return (
            0.28 * mse
            + 2.60 * overshoot
            + 0.95 * terminal_error
            + 0.45 * iae
            + 0.45 * settling_norm
            + 0.40 * effort_ratio
            + 0.70 * sat_ratio
            + 0.20 * oscillation
        )
    if style_label == "aggressive":
        safety_penalty = 0.0
        if overshoot > 0.25 * target_scale:
            safety_penalty += 100.0
        if effort_ratio > 0.98 or sat_ratio > 0.18:
            safety_penalty += 50.0
        return (
            0.04 * mse
            + 1.90 * early_iae
            + 1.55 * settling_norm
            + 0.05 * overshoot
            + 0.18 * terminal_error
            + 0.03 * oscillation
            + 0.02 * iae
            + safety_penalty
        )
    return (
        0.55 * mse
        + 0.55 * early_iae
        + 0.55 * overshoot
        + 0.45 * terminal_error
        + 0.25 * settling_norm
        + 0.15 * effort_ratio
        + 0.10 * oscillation
    )


def _last_switch_index(rollout: dict) -> int:
    r = np.asarray(rollout.get("r", []), dtype=float)
    if len(r) < 2:
        return 0
    switch_indices = np.where(np.abs(np.diff(r)) > 1e-6)[0]
    if len(switch_indices) == 0:
        return 0
    return int(switch_indices[-1] + 1)


def _early_window_iae(rollout: dict, *, ratio: float = 0.30, after_last_switch: bool = False) -> float:
    e = np.asarray(rollout["e"], dtype=float)
    t = np.asarray(rollout["t"], dtype=float)
    if len(e) == 0:
        return 0.0
    start = _last_switch_index(rollout) if after_last_switch else 0
    tail = e[start:]
    end = max(1, int(len(tail) * ratio))
    if len(t) >= 2:
        dt = float(t[1] - t[0])
    else:
        dt = 0.0
    return float(np.sum(np.abs(tail[:end])) * dt)


def _normalized_settling_time(
    rollout: dict,
    *,
    tolerance_ratio: float = 0.05,
    hold_ratio: float = 0.05,
) -> float:
    y = np.asarray(rollout["y"], dtype=float)
    r = np.asarray(rollout.get("r", []), dtype=float)
    t = np.asarray(rollout["t"], dtype=float)
    if len(y) == 0:
        return 1.0
    start_idx = _last_switch_index(rollout)
    target = float(r[-1]) if len(r) else 0.0
    scale = max(abs(target), 1.0)
    tol = tolerance_ratio * scale
    hold_steps = max(3, int(len(y) * hold_ratio))
    for idx in range(start_idx, max(start_idx + 1, len(y) - hold_steps + 1)):
        segment = y[idx : idx + hold_steps]
        if np.all(np.abs(segment - target) <= tol):
            settled_time = float(t[min(idx, len(t) - 1)] - t[min(start_idx, len(t) - 1)]) if len(t) else float(idx - start_idx)
            total_time = float(t[-1] - t[min(start_idx, len(t) - 1)]) if len(t) else float(max(len(y) - start_idx, 1))
            return settled_time / max(total_time, 1e-6)
    return 1.0


def _oscillation_index(rollout: dict) -> float:
    y = np.asarray(rollout["y"], dtype=float)
    t = np.asarray(rollout["t"], dtype=float)
    if len(y) < 3:
        return 0.0
    if len(t) >= 2:
        dt = float(t[1] - t[0])
    else:
        dt = 1.0
    dy = np.diff(y) / max(dt, 1e-6)
    return float(np.sqrt(np.mean(dy**2)))


def _saturation_ratio(rollout: dict, *, u_max: float | None) -> float:
    if u_max is None:
        return 0.0
    u = np.asarray(rollout["u"], dtype=float)
    if len(u) == 0:
        return 0.0
    threshold = 0.98 * abs(float(u_max))
    return float(np.mean(np.abs(u) >= threshold))


def _run_best_identification_attempt(
    *,
    scenario,
    plant_config,
    config: GeneratorConfig,
) -> tuple[dict, dict]:
    best_rollout = None
    best_result = None
    best_score = -np.inf

    for gain_margin, hysteresis, integrator_gain in product(
        config.identification_search_gain_margins,
        config.identification_search_hysteresis,
        config.identification_search_integrator_gains,
    ):
        rollout = _run_identification_attempt(
            scenario=scenario,
            plant_config=plant_config,
            config=config,
            gain_margin=float(gain_margin),
            hysteresis=float(hysteresis),
            integrator_gain=float(integrator_gain),
        )
        result = identify_frequency_response(
            identification_rollout=rollout,
            dt=config.dt,
        nperseg=config.frf_nperseg,
        coherence_threshold=config.coherence_threshold,
        w_min=config.frf_w_min,
        w_max=config.frf_w_max,
        frequency_multipliers=config.frequency_point_multipliers,
    )

        oscillation = result.get("oscillation", {}) if isinstance(result, dict) else {}
        score = _identification_score(result=result, oscillation=oscillation)
        if score > best_score:
            best_score = score
            best_rollout = rollout
            best_result = result
        if result.get("ok", False):
            break

    if best_rollout is None or best_result is None:
        # Fall back to a single default attempt; should be unreachable in practice.
        best_rollout = _run_identification_attempt(
            scenario=scenario,
            plant_config=plant_config,
            config=config,
            gain_margin=float(config.relay_gain_margin),
            hysteresis=float(config.relay_hysteresis),
            integrator_gain=float(config.relay_integrator_gain),
        )
        best_result = identify_frequency_response(
            identification_rollout=best_rollout,
            dt=config.dt,
            nperseg=config.frf_nperseg,
            coherence_threshold=config.coherence_threshold,
            w_min=config.frf_w_min,
            w_max=config.frf_w_max,
        )
    return best_rollout, best_result


def _run_identification_attempt(
    *,
    scenario,
    plant_config,
    config: GeneratorConfig,
    gain_margin: float,
    hysteresis: float,
    integrator_gain: float,
    setpoint_override: float | None = None,
    disturbance_std_override: float | None = None,
    y0: float = 0.0,
    ydot0: float = 0.0,
    u0: float = 0.0,
    seed: int | None = None,
) -> dict:
    dc_gain = float(plant_config.numerator / max(plant_config.a0, 1e-6))
    identification_setpoint = float(scenario.setpoint if setpoint_override is None else setpoint_override)
    identification_disturbance = float(
        scenario.disturbance_std if disturbance_std_override is None else disturbance_std_override
    )
    relay_target_amplitude = float(gain_margin * abs(identification_setpoint) / max(dc_gain, 1e-6))
    ident_config = RelayIdentificationConfig(
        dt=config.dt,
        relay_amplitude=max(float(config.relay_amplitude), relay_target_amplitude),
        hysteresis=hysteresis,
        integrator_gain=integrator_gain,
        integral_limit=None if config.u_max is None else 0.8 * abs(float(config.u_max)) / max(float(integrator_gain), 1e-6),
        u_min=config.u_min,
        u_max=config.u_max,
    )
    total_steps = int(config.identification_steps)
    rollout = rollout_with_relay_identification(
        plant_config=plant_config,
        ident_config=ident_config,
        setpoint=identification_setpoint,
        n_steps=total_steps,
        disturbance_std=identification_disturbance,
        y0=y0,
        ydot0=ydot0,
        u0=u0,
        seed=scenario.seed if seed is None else seed,
    )
    while total_steps < int(config.identification_max_steps):
        crossings = _count_error_sign_changes(rollout["e"])
        if crossings >= 3:
            break
        extra_steps = min(int(config.identification_steps), int(config.identification_max_steps) - total_steps)
        extra_rollout = rollout_with_relay_identification(
            plant_config=plant_config,
            ident_config=ident_config,
            setpoint=identification_setpoint,
            n_steps=extra_steps,
            disturbance_std=identification_disturbance,
            y0=float(rollout["final_y"]),
            ydot0=float(rollout["final_ydot"]),
            u0=float(rollout["final_u"]),
            seed=(scenario.seed if seed is None else seed) + total_steps,
        )
        rollout = _concat_rollouts(rollout, extra_rollout)
        total_steps += extra_steps
    rollout["ident_config"] = ident_config
    return rollout


def _identification_score(*, result: dict, oscillation: dict) -> float:
    if result.get("ok", False):
        return 100.0 + float(result.get("coherence") or 0.0)
    stable = bool(oscillation.get("stable", False))
    num_cycles = float(oscillation.get("num_cycles", 0))
    stability_score = float(oscillation.get("stability_score", 0.0))
    usable_points = float(result.get("usable_points", 0))
    return (
        (20.0 if stable else 0.0)
        + 2.0 * num_cycles
        + 10.0 * stability_score
        + usable_points
    )


def _count_error_sign_changes(error_signal: np.ndarray) -> int:
    e = np.asarray(error_signal, dtype=float)
    if len(e) < 2:
        return 0
    sign = np.sign(e)
    sign[sign == 0.0] = 1.0
    return int(np.sum(sign[:-1] * sign[1:] < 0.0))


def _concat_rollouts(first: dict, second: dict) -> dict:
    combined = {}
    for key, value in first.items():
        if key in {"mse", "ise", "iae", "overshoot", "terminal_error", "final_y", "final_ydot", "final_u", "max_abs_u", "max_abs_y"}:
            continue
        if key == "t":
            dt = float(second["t"][1] - second["t"][0]) if len(second["t"]) >= 2 else 0.0
            offset = float(first["t"][-1]) + dt if len(first["t"]) else 0.0
            combined["t"] = np.concatenate([np.asarray(first["t"]), np.asarray(second["t"]) + offset]).astype(np.float32)
        elif isinstance(value, np.ndarray):
            combined[key] = np.concatenate([np.asarray(first[key]), np.asarray(second[key])])
        else:
            combined[key] = value

    e = np.asarray(combined["e"], dtype=np.float32)
    y = np.asarray(combined["y"], dtype=np.float32)
    r = np.asarray(combined["r"], dtype=np.float32)
    u = np.asarray(combined["u"], dtype=np.float32)
    dt = float(combined["t"][1] - combined["t"][0]) if len(combined["t"]) >= 2 else 0.0
    combined["mse"] = float(np.mean(e**2))
    combined["ise"] = float(np.sum(e**2) * dt)
    combined["iae"] = float(np.sum(np.abs(e)) * dt)
    combined["overshoot"] = float(np.max(np.maximum(y - r, 0.0))) if len(y) else 0.0
    combined["terminal_error"] = float(e[-1])
    combined["final_y"] = float(y[-1])
    combined["final_ydot"] = float(second["final_ydot"])
    combined["final_u"] = float(u[-1])
    combined["max_abs_u"] = float(np.max(np.abs(u)))
    combined["max_abs_y"] = float(np.max(np.abs(y)))
    combined["setpoint"] = float(r[-1]) if len(r) else float(first["setpoint"])
    return combined
