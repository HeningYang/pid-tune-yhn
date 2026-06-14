from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class MultiObjectivePIDPriorConfig:
    kp_range: tuple[float, float] = (0.0, 20.0)
    ki_range: tuple[float, float] = (0.0, 5.0)
    kd_range: tuple[float, float] = (0.0, 8.0)
    pid_filter_n: float = 20.0

    num_global_samples: int = 8000
    num_elite: int = 12
    num_refine_rounds: int = 8
    seed: int = 0

    target_crossover: float | None = None
    crossover_weight: float = 0.10
    low_frequency_weight: float = 2.0
    low_loop_gain_min: float = 0.65
    low_loop_weight: float = 30.0
    phase_margin_min_deg: float = 75.0
    phase_margin_weight: float = 5.0
    gain_margin_min: float = 3.0
    gain_margin_weight: float = 2.0

    ms_max: float = 1.8
    ms_weight: float = 8.0
    mt_max: float = 1.45
    mt_weight: float = 5.0
    flexible_band_min: float | None = None
    flexible_weight: float = 5.0

    control_weight: float = 0.25
    max_reference_to_control: float | None = None
    setpoint_for_step_check: float | None = None
    u_limit_for_step_check: float | None = None
    step_control_fraction: float = 0.80
    step_control_weight: float = 6.0

    kd_floor: float = 0.0
    kd_floor_weight: float = 4.0
    kp_floor: float = 0.0
    kp_floor_weight: float = 0.0
    ki_kp_ratio_target: float | None = None
    ki_kp_ratio_weight: float = 60.0
    gain_regularization_weight: float = 0.08
    add_virtual_low_frequency_points: bool = True


def optimize_multiobjective_pid_prior(
    identification_result: dict,
    *,
    config: MultiObjectivePIDPriorConfig,
    initial_candidates: list[dict] | None = None,
) -> dict:
    if not identification_result.get("ok", False):
        return {
            "gains": np.asarray([0.0, 0.0, 0.0], dtype=np.float32),
            "source": "multi_objective_frequency_failed",
            "style_label": "multi_objective",
            "score": float("inf"),
            "objective": float("inf"),
            "reason": str(identification_result.get("reason", "identification_failed")),
            "config": asdict(config),
        }

    curve = _extract_frequency_curve(identification_result)
    if len(curve["w"]) < 3:
        return {
            "gains": np.asarray([0.0, 0.0, 0.0], dtype=np.float32),
            "source": "multi_objective_frequency_failed",
            "style_label": "multi_objective",
            "score": float("inf"),
            "objective": float("inf"),
            "reason": "too_few_frequency_points",
            "config": asdict(config),
        }

    rng = np.random.default_rng(int(config.seed))
    seeds = _candidate_seed_gains(initial_candidates, config)
    samples = _sample_global_gains(rng, config, max(0, int(config.num_global_samples)))
    if len(seeds):
        samples = np.vstack([seeds, samples]) if len(samples) else seeds

    evaluated = [_evaluate_gain_vector(row, curve, config) for row in samples]
    evaluated.sort(key=lambda item: float(item["objective"]))
    elites = evaluated[: max(1, min(int(config.num_elite), len(evaluated)))]

    refined: list[dict] = []
    for item in elites:
        refined.append(_refine_gain_vector(np.asarray(item["gains"], dtype=float), curve, config))
    all_items = evaluated + refined
    all_items.sort(key=lambda item: float(item["objective"]))
    best = dict(all_items[0])
    best["gains"] = np.asarray(best["gains"], dtype=np.float32)
    best["source"] = "multi_objective_frequency"
    best["style_label"] = "multi_objective"
    best["score"] = float(best["objective"])
    best["config"] = asdict(config)
    best["num_evaluated"] = int(len(evaluated) + len(refined))
    best["frequency_points_used"] = int(len(curve["w"]))
    return best


def _extract_frequency_curve(identification_result: dict) -> dict:
    selected_w = np.asarray(identification_result.get("w", np.array([])), dtype=float)
    selected_p = np.asarray(identification_result.get("P_hat", np.array([])), dtype=complex)
    selected_coh = np.asarray(identification_result.get("coherence_curve", np.array([])), dtype=float)
    w_full = np.asarray(identification_result.get("w_full", selected_w), dtype=float)
    p_full = np.asarray(identification_result.get("P_hat_full", selected_p), dtype=complex)
    coh_full = np.asarray(identification_result.get("coherence_full", selected_coh), dtype=float)

    if len(w_full) >= max(4, len(selected_w)):
        w = w_full
        p = p_full
        coh = coh_full
        if len(selected_w):
            mask_band = (w >= float(np.min(selected_w))) & (w <= float(np.max(selected_w)))
            if np.sum(mask_band) >= 4:
                w = w[mask_band]
                p = p[mask_band]
                coh = coh[mask_band]
    else:
        w = selected_w
        p = selected_p
        coh = selected_coh

    valid = np.isfinite(w) & (w > 0.0) & np.isfinite(np.real(p)) & np.isfinite(np.imag(p)) & np.isfinite(coh)
    w = np.asarray(w[valid], dtype=float)
    p = np.asarray(p[valid], dtype=complex)
    coh = np.clip(np.asarray(coh[valid], dtype=float), 1e-3, 1.0)
    fundamental = identification_result.get("fundamental", {}) or {}
    w0 = fundamental.get("w0")
    if w0 is None or not np.isfinite(float(w0)) or float(w0) <= 0.0:
        w0 = float(np.quantile(w, 0.25)) if len(w) else 1.0
    w0 = float(w0)
    if len(w):
        low_count = max(1, min(4, len(w)))
        idx_low = np.argsort(w)[:low_count]
        kdc_hat = max(float(np.quantile(np.abs(p[idx_low]), 0.75)), 1e-6)
        virtual_w = np.asarray([0.03 * w0, 0.06 * w0, 0.12 * w0, 0.20 * w0], dtype=float)
        virtual_p = np.full(len(virtual_w), complex(kdc_hat, 0.0), dtype=complex)
        virtual_coh = np.full(len(virtual_w), 0.65, dtype=float)
        w = np.concatenate([w, virtual_w])
        p = np.concatenate([p, virtual_p])
        coh = np.concatenate([coh, virtual_coh])

    order = np.argsort(w)
    w = w[order]
    p = p[order]
    coh = coh[order]
    return {"w": w, "P": p, "coherence": coh, "w0": float(w0)}


def _candidate_seed_gains(initial_candidates: list[dict] | None, config: MultiObjectivePIDPriorConfig) -> np.ndarray:
    if not initial_candidates:
        return np.zeros((0, 3), dtype=float)
    rows = []
    for item in initial_candidates:
        if "gains" not in item:
            continue
        gains = np.asarray(item["gains"], dtype=float)
        if gains.shape != (3,) or not np.all(np.isfinite(gains)):
            continue
        rows.append(_clip_gains(gains, config))
    return np.asarray(rows, dtype=float) if rows else np.zeros((0, 3), dtype=float)


def _sample_global_gains(
    rng: np.random.Generator,
    config: MultiObjectivePIDPriorConfig,
    n: int,
) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    ranges = np.asarray([config.kp_range, config.ki_range, config.kd_range], dtype=float)
    low = ranges[:, 0]
    high = ranges[:, 1]
    samples = np.empty((n, 3), dtype=float)
    mix = rng.uniform(size=(n, 3))
    linear = low + rng.uniform(size=(n, 3)) * (high - low)
    log_samples = np.empty((n, 3), dtype=float)
    for idx in range(3):
        upper = max(float(high[idx]), 1e-9)
        lower = max(float(low[idx]), 1e-9)
        if lower <= 0.0:
            lower = upper * 1e-4
        log_samples[:, idx] = np.exp(rng.uniform(np.log(lower), np.log(upper), size=n))
        if float(low[idx]) <= 0.0:
            zero_mask = rng.uniform(size=n) < 0.08
            log_samples[zero_mask, idx] = 0.0
    samples[:, :] = np.where(mix < 0.55, linear, log_samples)
    if config.kd_floor > 0.0:
        floor_mask = rng.uniform(size=n) < 0.35
        samples[floor_mask, 2] = np.maximum(samples[floor_mask, 2], float(config.kd_floor))
    return samples


def _evaluate_gain_vector(
    gains: np.ndarray,
    curve: dict,
    config: MultiObjectivePIDPriorConfig,
) -> dict:
    gains = _clip_gains(np.asarray(gains, dtype=float), config)
    kp, ki, kd = (float(x) for x in gains)
    w = np.asarray(curve["w"], dtype=float)
    p = np.asarray(curve["P"], dtype=complex)
    coherence = np.asarray(curve["coherence"], dtype=float)
    w0 = float(curve["w0"])

    c = _pid_frequency_response(kp, ki, kd, w, float(config.pid_filter_n))
    loop = c * p
    denominator = 1.0 + loop
    if np.any(np.abs(denominator) < 1e-8):
        return _invalid_objective(gains, "near_singularity")
    sensitivity = 1.0 / denominator
    complementary = loop / denominator
    control_from_reference = c * sensitivity

    weights = np.sqrt(np.clip(coherence, 1e-3, 1.0))
    weights = weights / max(float(np.mean(weights)), 1e-6)

    low_mask = w <= max(1.15 * w0, float(np.quantile(w, 0.35)))
    if not np.any(low_mask):
        low_mask = np.arange(len(w)) <= max(0, len(w) // 3)
    low_frequency_error = _weighted_mean(np.abs(sensitivity[low_mask]) ** 2, weights[low_mask])
    low_loop_deficit = _weighted_mean(
        np.maximum(0.0, float(config.low_loop_gain_min) - np.abs(loop[low_mask])) ** 2,
        weights[low_mask],
    )

    crossover = _gain_crossover(w, loop)
    target_wc = _target_crossover(config, curve)
    crossover_error = np.log(max(crossover["wg"], 1e-6) / max(target_wc, 1e-6)) ** 2
    if not bool(crossover["crossed"]):
        crossover_error += 1.0

    phase_margin = float(crossover["phase_margin_deg"])
    phase_deficit = max(0.0, float(config.phase_margin_min_deg) - phase_margin) / 45.0
    gain_margin = _gain_margin(w, loop)
    if np.isinf(gain_margin):
        gain_margin_deficit = 0.0
    else:
        gain_margin_deficit = max(0.0, float(config.gain_margin_min) - float(gain_margin)) / max(float(config.gain_margin_min), 1e-6)

    ms = float(np.max(np.abs(sensitivity)))
    mt = float(np.max(np.abs(complementary)))
    ms_excess = max(0.0, ms - float(config.ms_max)) / max(float(config.ms_max), 1e-6)
    mt_excess = max(0.0, mt - float(config.mt_max)) / max(float(config.mt_max), 1e-6)

    flex_min = _flexible_band_min(config, curve)
    flex_mask = w >= flex_min
    if np.any(flex_mask):
        flexible_excitation = _weighted_mean(np.abs(complementary[flex_mask]) ** 2, weights[flex_mask])
    else:
        flexible_excitation = 0.0

    control_scale = _control_scale(config)
    control_rms = _weighted_mean((np.abs(control_from_reference) / control_scale) ** 2, weights)
    control_penalty = control_rms
    if config.max_reference_to_control is not None:
        control_peak = float(np.max(np.abs(control_from_reference)))
        control_penalty += max(0.0, control_peak / max(float(config.max_reference_to_control), 1e-6) - 1.0) ** 2

    step_penalty = 0.0
    if config.setpoint_for_step_check is not None and config.u_limit_for_step_check is not None:
        allowed = max(float(config.step_control_fraction) * abs(float(config.u_limit_for_step_check)), 1e-6)
        step_u = abs(kp * float(config.setpoint_for_step_check))
        step_penalty = max(0.0, step_u / allowed - 1.0) ** 2

    kd_floor_penalty = 0.0
    if config.kd_floor > 0.0:
        kd_floor_penalty = max(0.0, (float(config.kd_floor) - kd) / max(float(config.kd_floor), 1e-6)) ** 2

    kp_floor_penalty = 0.0
    if config.kp_floor > 0.0 and config.kp_floor_weight > 0.0:
        kp_floor_penalty = max(0.0, (float(config.kp_floor) - kp) / max(float(config.kp_floor), 1e-6)) ** 2

    ratio_penalty = 0.0
    if config.ki_kp_ratio_target is not None and kp > 1e-9:
        ratio_penalty = (ki / kp - float(config.ki_kp_ratio_target)) ** 2

    regularization = (
        (kp / max(float(config.kp_range[1]), 1e-6)) ** 2
        + (ki / max(float(config.ki_range[1]), 1e-6)) ** 2
        + (kd / max(float(config.kd_range[1]), 1e-6)) ** 2
    )

    objective = (
        float(config.low_frequency_weight) * low_frequency_error
        + float(config.low_loop_weight) * low_loop_deficit
        + float(config.crossover_weight) * crossover_error
        + float(config.phase_margin_weight) * phase_deficit**2
        + float(config.gain_margin_weight) * gain_margin_deficit**2
        + float(config.ms_weight) * ms_excess**2
        + float(config.mt_weight) * mt_excess**2
        + float(config.flexible_weight) * flexible_excitation
        + float(config.control_weight) * control_penalty
        + float(config.step_control_weight) * step_penalty
        + float(config.kd_floor_weight) * kd_floor_penalty
        + float(config.kp_floor_weight) * kp_floor_penalty
        + float(config.ki_kp_ratio_weight) * ratio_penalty
        + float(config.gain_regularization_weight) * regularization
    )

    if not np.isfinite(objective):
        return _invalid_objective(gains, "nonfinite_objective")
    return {
        "gains": gains,
        "objective": float(objective),
        "low_frequency_error": float(low_frequency_error),
        "low_loop_deficit": float(low_loop_deficit),
        "crossover_error": float(crossover_error),
        "phase_margin_deg": phase_margin,
        "phase_margin_deficit": float(phase_deficit),
        "gain_margin": float(gain_margin) if np.isfinite(gain_margin) else None,
        "gain_margin_deficit": float(gain_margin_deficit),
        "ms": ms,
        "mt": mt,
        "flexible_band_min": float(flex_min),
        "flexible_excitation": float(flexible_excitation),
        "control_penalty": float(control_penalty),
        "step_control_penalty": float(step_penalty),
        "kd_floor_penalty": float(kd_floor_penalty),
        "kp_floor_penalty": float(kp_floor_penalty),
        "ki_kp_ratio_penalty": float(ratio_penalty),
        "gain_regularization": float(regularization),
        "wg": float(crossover["wg"]),
        "target_wc": float(target_wc),
        "gain_crossed": bool(crossover["crossed"]),
    }


def _refine_gain_vector(
    initial: np.ndarray,
    curve: dict,
    config: MultiObjectivePIDPriorConfig,
) -> dict:
    best = _evaluate_gain_vector(initial, curve, config)
    ranges = np.asarray([config.kp_range, config.ki_range, config.kd_range], dtype=float)
    step = 0.20 * (ranges[:, 1] - ranges[:, 0])
    step = np.maximum(step, np.asarray([0.05, 0.01, 0.02], dtype=float))

    for _ in range(max(1, int(config.num_refine_rounds))):
        improved = False
        current = np.asarray(best["gains"], dtype=float)
        for idx in range(3):
            for sign in (-1.0, 1.0):
                trial = current.copy()
                trial[idx] += sign * step[idx]
                trial = _clip_gains(trial, config)
                item = _evaluate_gain_vector(trial, curve, config)
                if float(item["objective"]) < float(best["objective"]):
                    best = item
                    improved = True
                    current = np.asarray(best["gains"], dtype=float)
        if not improved:
            step *= 0.45
        else:
            step *= 0.75
    return best


def _target_crossover(config: MultiObjectivePIDPriorConfig, curve: dict) -> float:
    if config.target_crossover is not None:
        return max(float(config.target_crossover), 1e-6)
    w = np.asarray(curve["w"], dtype=float)
    w0 = float(curve["w0"])
    if len(w) == 0:
        return max(w0, 1e-6)
    return float(np.clip(1.4 * w0, float(np.quantile(w, 0.20)), float(np.quantile(w, 0.55))))


def _control_scale(config: MultiObjectivePIDPriorConfig) -> float:
    if config.u_limit_for_step_check is not None and config.setpoint_for_step_check is not None:
        return max(abs(float(config.u_limit_for_step_check)) / max(abs(float(config.setpoint_for_step_check)), 1e-6), 1e-6)
    if config.max_reference_to_control is not None:
        return max(float(config.max_reference_to_control), 1e-6)
    return 10.0


def _flexible_band_min(config: MultiObjectivePIDPriorConfig, curve: dict) -> float:
    if config.flexible_band_min is not None:
        return max(float(config.flexible_band_min), 1e-6)
    w = np.asarray(curve["w"], dtype=float)
    w0 = float(curve["w0"])
    if len(w) == 0:
        return 2.5 * w0
    return float(max(2.5 * w0, np.quantile(w, 0.65)))


def _clip_gains(gains: np.ndarray, config: MultiObjectivePIDPriorConfig) -> np.ndarray:
    out = np.asarray(gains, dtype=float).copy()
    out[0] = np.clip(out[0], float(config.kp_range[0]), float(config.kp_range[1]))
    out[1] = np.clip(out[1], float(config.ki_range[0]), float(config.ki_range[1]))
    out[2] = np.clip(out[2], float(config.kd_range[0]), float(config.kd_range[1]))
    return out


def _pid_frequency_response(kp: float, ki: float, kd: float, w: np.ndarray, pid_filter_n: float) -> np.ndarray:
    s = 1j * np.asarray(w, dtype=float)
    return float(kp) + float(ki) / (s + 1e-12) + (float(kd) * s) / (1.0 + s / float(pid_filter_n))


def _gain_crossover(w: np.ndarray, loop: np.ndarray) -> dict[str, Any]:
    w = np.asarray(w, dtype=float)
    mag = np.abs(loop)
    phase = np.unwrap(np.angle(loop))
    valid = np.isfinite(w) & (w > 0.0) & np.isfinite(mag) & (mag > 0.0) & np.isfinite(phase)
    w = w[valid]
    mag = mag[valid]
    phase = phase[valid]
    if len(w) == 0:
        return {"wg": 1.0, "phase_margin_deg": -180.0, "crossed": False}
    log_mag = np.log(mag)
    crossings = np.where(np.diff(np.signbit(log_mag)))[0]
    if len(crossings):
        idx = int(crossings[0])
        alpha = float((0.0 - log_mag[idx]) / (log_mag[idx + 1] - log_mag[idx] + 1e-12))
        log_wg = np.log(w[idx]) + alpha * (np.log(w[idx + 1]) - np.log(w[idx]))
        phase_wg = phase[idx] + alpha * (phase[idx + 1] - phase[idx])
        crossed = True
    else:
        idx = int(np.argmin(np.abs(log_mag)))
        log_wg = np.log(w[idx])
        phase_wg = phase[idx]
        crossed = False
    phase_margin_deg = 180.0 + np.rad2deg(phase_wg)
    while phase_margin_deg > 180.0:
        phase_margin_deg -= 360.0
    while phase_margin_deg < -180.0:
        phase_margin_deg += 360.0
    return {"wg": float(np.exp(log_wg)), "phase_margin_deg": float(phase_margin_deg), "crossed": bool(crossed)}


def _gain_margin(w: np.ndarray, loop: np.ndarray) -> float:
    w = np.asarray(w, dtype=float)
    mag = np.abs(loop)
    phase = np.unwrap(np.angle(loop))
    valid = np.isfinite(w) & (w > 0.0) & np.isfinite(mag) & (mag > 0.0) & np.isfinite(phase)
    mag = mag[valid]
    phase = phase[valid]
    if len(mag) < 2:
        return float("inf")
    target = -np.pi
    shifted = phase - target
    crossings = np.where(np.diff(np.signbit(shifted)))[0]
    if not len(crossings):
        return float("inf")
    idx = int(crossings[0])
    alpha = float((0.0 - shifted[idx]) / (shifted[idx + 1] - shifted[idx] + 1e-12))
    log_mag = np.log(mag[idx]) + alpha * (np.log(mag[idx + 1]) - np.log(mag[idx]))
    return float(1.0 / max(np.exp(log_mag), 1e-12))


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if len(values) == 0:
        return 0.0
    return float(np.sum(values * weights) / max(float(np.sum(weights)), 1e-12))


def _invalid_objective(gains: np.ndarray, reason: str) -> dict:
    return {
        "gains": np.asarray(gains, dtype=float),
        "objective": float("inf"),
        "reason": reason,
    }
