from __future__ import annotations

import numpy as np


def detect_stable_oscillation(
    rollout: dict,
    *,
    signal_key: str = "y",
    tail_ratio: float = 0.4,
    min_cycles: int = 4,
    period_cv_max: float = 0.25,
    amplitude_cv_max: float = 0.35,
    drift_ratio_max: float = 0.25,
) -> dict:
    t = np.asarray(rollout["t"], dtype=float)
    signal = np.asarray(rollout[signal_key], dtype=float)
    if len(signal) < 16 or len(t) != len(signal):
        return _unstable_report(reason="too_short")

    start = int(max(0, min(len(signal) - 1, round((1.0 - tail_ratio) * len(signal)))))
    segment_t = t[start:]
    segment_signal = signal[start:]
    if len(segment_signal) < 16:
        return _unstable_report(reason="tail_too_short")

    centered = segment_signal - float(np.mean(segment_signal))
    up_crossings = _find_up_crossings(segment_t, centered)
    if len(up_crossings) < min_cycles + 1:
        return _unstable_report(reason="too_few_crossings", segment_start=start, num_cycles=max(0, len(up_crossings) - 1))

    periods = np.diff(up_crossings)
    mean_period = float(np.mean(periods)) if len(periods) else np.inf
    if not np.isfinite(mean_period) or mean_period <= 0.0:
        return _unstable_report(reason="invalid_period", segment_start=start)

    cycle_amplitudes = []
    crossing_indices = np.searchsorted(segment_t, up_crossings)
    for idx0, idx1 in zip(crossing_indices[:-1], crossing_indices[1:]):
        idx1 = min(idx1, len(segment_signal) - 1)
        if idx1 <= idx0:
            continue
        cycle = segment_signal[idx0:idx1 + 1]
        cycle_amplitudes.append(float(np.max(cycle) - np.min(cycle)))
    cycle_amplitudes = np.asarray(cycle_amplitudes, dtype=float)

    period_cv = _coefficient_of_variation(periods)
    amplitude_cv = _coefficient_of_variation(cycle_amplitudes)
    mean_amplitude = float(np.mean(cycle_amplitudes)) if len(cycle_amplitudes) else 0.0

    third = max(1, len(segment_signal) // 3)
    mean_front = float(np.mean(segment_signal[:third]))
    mean_back = float(np.mean(segment_signal[-third:]))
    drift_ratio = abs(mean_back - mean_front) / max(mean_amplitude, 1e-6)

    stable = (
        len(periods) >= min_cycles
        and period_cv <= period_cv_max
        and amplitude_cv <= amplitude_cv_max
        and drift_ratio <= drift_ratio_max
    )
    stability_score = max(
        0.0,
        1.0 - 0.8 * period_cv - 0.6 * amplitude_cv - 0.6 * min(drift_ratio, 1.0),
    )
    return {
        "stable": bool(stable),
        "reason": None if stable else "oscillation_unstable",
        "segment_start": start,
        "num_cycles": int(len(periods)),
        "up_crossings": up_crossings,
        "period_seconds": mean_period,
        "f0_hz": 1.0 / mean_period,
        "period_cv": float(period_cv),
        "amplitude_cv": float(amplitude_cv),
        "drift_ratio": float(drift_ratio),
        "stability_score": float(stability_score),
    }


def extract_fundamental_frequency(
    rollout: dict,
    oscillation_report: dict,
    *,
    signal_key: str = "y",
) -> dict:
    if not oscillation_report.get("stable", False):
        return {
            "ok": False,
            "reason": oscillation_report.get("reason", "oscillation_unstable"),
            "f0_hz": None,
            "w0": None,
            "fft_peak_hz": None,
        }

    start = int(oscillation_report["segment_start"])
    t = np.asarray(rollout["t"][start:], dtype=float)
    signal = np.asarray(rollout[signal_key][start:], dtype=float)
    if len(signal) < 16:
        return {"ok": False, "reason": "segment_too_short", "f0_hz": None, "w0": None, "fft_peak_hz": None}

    fft_peak_hz = _dominant_fft_frequency(t, signal)
    f0_hz = float(oscillation_report["f0_hz"])
    if fft_peak_hz is not None and np.isfinite(fft_peak_hz):
        f0_hz = 0.5 * f0_hz + 0.5 * float(fft_peak_hz)
    return {
        "ok": True,
        "reason": None,
        "f0_hz": float(f0_hz),
        "w0": float(2.0 * np.pi * f0_hz),
        "fft_peak_hz": None if fft_peak_hz is None else float(fft_peak_hz),
    }


def build_frequency_points_from_limit_cycle(
    rollout: dict,
    *,
    segment_start: int,
    f0_hz: float,
    input_key: str = "u_plant",
    output_key: str = "y",
    multipliers: tuple[float, ...] = (0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.2, 4.0, 5.0, 6.5, 8.0),
    min_input_mag_ratio: float = 0.01,
) -> dict:
    t = np.asarray(rollout["t"][segment_start:], dtype=float)
    u = np.asarray(rollout[input_key][segment_start:], dtype=float)
    y = np.asarray(rollout[output_key][segment_start:], dtype=float)
    if len(t) < 16 or len(u) != len(y) or len(u) != len(t):
        return {"ok": False, "reason": "segment_too_short", "w_points": np.array([]), "P_points": np.array([]), "weights": np.array([])}

    dt = float(t[1] - t[0]) if len(t) >= 2 else 0.0
    if dt <= 0.0:
        return {"ok": False, "reason": "invalid_dt", "w_points": np.array([]), "P_points": np.array([]), "weights": np.array([])}

    u = u - float(np.mean(u))
    y = y - float(np.mean(y))
    window = np.hanning(len(u))
    U = np.fft.rfft(u * window)
    Y = np.fft.rfft(y * window)
    freqs = np.fft.rfftfreq(len(u), d=dt)

    if len(freqs) < 2:
        return {"ok": False, "reason": "insufficient_fft_bins", "w_points": np.array([]), "P_points": np.array([]), "weights": np.array([])}

    nyquist_hz = 0.5 / dt
    target_freqs = np.asarray(
        [max(1e-6, float(f0_hz) * float(m)) for m in multipliers if float(f0_hz) * float(m) < 0.9 * nyquist_hz],
        dtype=float,
    )
    if len(target_freqs) == 0:
        return {"ok": False, "reason": "no_target_frequencies", "w_points": np.array([]), "P_points": np.array([]), "weights": np.array([])}
    P_points = []
    weights = []
    valid_freqs = []
    input_mags = np.abs(U)
    max_input_mag = float(np.max(input_mags)) if len(input_mags) else 0.0

    for target_freq in target_freqs:
        Yk = _interp_complex(freqs, Y, target_freq)
        Uk = _interp_complex(freqs, U, target_freq)
        if abs(Uk) < max(1e-8, min_input_mag_ratio * max_input_mag):
            continue
        valid_freqs.append(target_freq)
        P_points.append(Yk / Uk)
        weights.append(float(abs(Uk)))

    if len(valid_freqs) < 4:
        return {"ok": False, "reason": "too_few_frequency_points", "w_points": np.array([]), "P_points": np.array([]), "weights": np.array([])}

    weights = np.asarray(weights, dtype=float)
    if np.max(weights) > 0.0:
        weights = weights / np.max(weights)
    else:
        weights = np.ones_like(weights)

    return {
        "ok": True,
        "reason": None,
        "w_points": 2.0 * np.pi * np.asarray(valid_freqs, dtype=float),
        "P_points": np.asarray(P_points, dtype=complex),
        "weights": weights,
    }


def _unstable_report(*, reason: str, segment_start: int = 0, num_cycles: int = 0) -> dict:
    return {
        "stable": False,
        "reason": reason,
        "segment_start": int(segment_start),
        "num_cycles": int(num_cycles),
        "up_crossings": np.array([], dtype=float),
        "period_seconds": None,
        "f0_hz": None,
        "period_cv": np.inf,
        "amplitude_cv": np.inf,
        "drift_ratio": np.inf,
        "stability_score": 0.0,
    }


def _find_up_crossings(t: np.ndarray, signal: np.ndarray) -> np.ndarray:
    idx = np.where((signal[:-1] <= 0.0) & (signal[1:] > 0.0))[0]
    crossings = []
    for i in idx:
        t0, t1 = float(t[i]), float(t[i + 1])
        y0, y1 = float(signal[i]), float(signal[i + 1])
        if abs(y1 - y0) < 1e-12:
            crossings.append(t0)
        else:
            alpha = -y0 / (y1 - y0)
            crossings.append(t0 + alpha * (t1 - t0))
    return np.asarray(crossings, dtype=float)


def _coefficient_of_variation(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.inf
    mean_val = float(np.mean(values))
    if not np.isfinite(mean_val) or abs(mean_val) < 1e-12:
        return np.inf
    return float(np.std(values) / abs(mean_val))


def _dominant_fft_frequency(t: np.ndarray, signal: np.ndarray) -> float | None:
    if len(signal) < 16:
        return None
    dt = float(t[1] - t[0]) if len(t) >= 2 else 0.0
    if dt <= 0.0:
        return None
    centered = signal - float(np.mean(signal))
    window = np.hanning(len(centered))
    spectrum = np.fft.rfft(centered * window)
    freqs = np.fft.rfftfreq(len(centered), d=dt)
    magnitudes = np.abs(spectrum)
    if len(magnitudes) <= 1:
        return None
    magnitudes[0] = 0.0
    return float(freqs[int(np.argmax(magnitudes))])


def _interp_complex(freqs: np.ndarray, values: np.ndarray, target_freq: float) -> complex:
    real_part = np.interp(target_freq, freqs, np.real(values))
    imag_part = np.interp(target_freq, freqs, np.imag(values))
    return complex(real_part, imag_part)
