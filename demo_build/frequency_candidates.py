from __future__ import annotations

import numpy as np

from .oscillation_identification import (
    build_frequency_points_from_limit_cycle,
    detect_stable_oscillation,
    extract_fundamental_frequency,
)


def identify_frequency_response(
    identification_rollout: dict,
    *,
    dt: float,
    nperseg: int = 128,
    coherence_threshold: float = 0.3,
    w_min: float = 0.2,
    w_max: float = 25.0,
    mean_coherence_min: float = 0.15,
    usable_points_min: int = 3,
    frequency_multipliers: tuple[float, ...] = (0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.2, 4.0, 5.0, 6.5, 8.0),
) -> dict:
    oscillation = detect_stable_oscillation(
        identification_rollout,
        signal_key="e",
        tail_ratio=0.6,
        min_cycles=2,
        period_cv_max=0.35,
        amplitude_cv_max=0.5,
        drift_ratio_max=0.35,
    )
    if not oscillation["stable"]:
        return {
            "ok": False,
            "reason": str(oscillation["reason"]),
            "coherence": None,
            "usable_points": 0,
            "w": np.array([], dtype=float),
            "P_hat": np.array([], dtype=complex),
            "coherence_curve": np.array([], dtype=float),
            "oscillation": oscillation,
        }

    fundamental = extract_fundamental_frequency(
        identification_rollout,
        oscillation,
        signal_key="e",
    )
    if not fundamental["ok"]:
        return {
            "ok": False,
            "reason": str(fundamental["reason"]),
            "coherence": None,
            "usable_points": 0,
            "w": np.array([], dtype=float),
            "P_hat": np.array([], dtype=complex),
            "coherence_curve": np.array([], dtype=float),
            "oscillation": oscillation,
            "fundamental": fundamental,
        }

    segment_start = int(oscillation["segment_start"])
    tail_rollout = {
        "u_probe": np.asarray(identification_rollout["u_probe"][segment_start:], dtype=float),
        "u_plant": np.asarray(identification_rollout["u_plant"][segment_start:], dtype=float),
        "y": np.asarray(identification_rollout["y"][segment_start:], dtype=float),
        "t": np.asarray(identification_rollout["t"][segment_start:], dtype=float),
    }
    if len(tail_rollout["t"]) < 16:
        return {
            "ok": False,
            "reason": "tail_too_short",
            "coherence": None,
            "usable_points": 0,
            "w": np.array([], dtype=float),
            "P_hat": np.array([], dtype=complex),
            "coherence_curve": np.array([], dtype=float),
            "oscillation": oscillation,
            "fundamental": fundamental,
        }

    max_nperseg_for_averaging = max(int(nperseg), int(2 * len(tail_rollout["t"]) / 5))
    nperseg_used = min(max(int(nperseg), 512), max_nperseg_for_averaging)
    w_full, P_full, coherence_full = estimate_plant_frf_iv_fft(
        u_plant=tail_rollout["u_plant"],
        y=tail_rollout["y"],
        u_probe=tail_rollout["u_probe"],
        dt=dt,
        nperseg=nperseg_used,
    )
    valid_full = np.isfinite(w_full) & np.isfinite(np.abs(P_full)) & np.isfinite(coherence_full)
    w_full = np.asarray(w_full[valid_full], dtype=float)
    P_full = np.asarray(P_full[valid_full], dtype=complex)
    coherence_full = np.asarray(coherence_full[valid_full], dtype=float)
    if len(w_full) < 4:
        return {
            "ok": False,
            "reason": "iv_fft_too_few_points",
            "coherence": None,
            "usable_points": 0,
            "w": np.array([], dtype=float),
            "P_hat": np.array([], dtype=complex),
            "coherence_curve": np.array([], dtype=float),
            "oscillation": oscillation,
            "fundamental": fundamental,
        }

    w_grid = np.asarray(w_full, dtype=float)
    P_grid = np.asarray(P_full, dtype=complex)
    coherence_grid = np.asarray(coherence_full, dtype=float)
    selection_w_min = min(float(w_min), max(float(np.min(w_grid[w_grid > 0.0])), 0.5 * float(fundamental["w0"])))
    selection_w_max = min(float(np.max(w_grid)), float(w_max), 8.0 * float(fundamental["w0"]))
    target_w = _select_adaptive_frequency_points(
        w=w_grid,
        coherence=coherence_grid,
        w0=float(fundamental["w0"]),
        w_min=selection_w_min,
        w_max=selection_w_max,
        coherence_threshold=float(coherence_threshold),
        min_points=max(int(usable_points_min), 4),
        target_points=max(8, 2 * int(usable_points_min)),
    )
    if len(target_w) < usable_points_min:
        nyquist_hz = 0.5 / dt
        target_freqs_hz = np.asarray(
            [
                max(1e-6, float(fundamental["f0_hz"]) * float(mult))
                for mult in frequency_multipliers
                if float(fundamental["f0_hz"]) * float(mult) < 0.9 * nyquist_hz
            ],
            dtype=float,
        )
        if len(target_freqs_hz) == 0:
            return {
                "ok": False,
                "reason": "no_target_frequencies",
                "coherence": None,
                "usable_points": 0,
                "w": np.array([], dtype=float),
                "P_hat": np.array([], dtype=complex),
                "coherence_curve": np.array([], dtype=float),
                "oscillation": oscillation,
                "fundamental": fundamental,
            }
        target_w = 2.0 * np.pi * target_freqs_hz
        points_mask = (target_w >= np.min(w_grid)) & (target_w <= np.max(w_grid))
        target_w = np.asarray(target_w[points_mask], dtype=float)

    if len(target_w) < usable_points_min:
        limit_cycle_points = build_frequency_points_from_limit_cycle(
            identification_rollout,
            segment_start=segment_start,
            f0_hz=float(fundamental["f0_hz"]),
            input_key="u_plant",
            output_key="y",
            multipliers=frequency_multipliers,
        )
        if not limit_cycle_points["ok"]:
            return {
                "ok": False,
                "reason": "too_few_target_points",
                "coherence": None,
                "usable_points": 0,
                "w": np.array([], dtype=float),
                "P_hat": np.array([], dtype=complex),
                "coherence_curve": np.array([], dtype=float),
                "oscillation": oscillation,
                "fundamental": fundamental,
                "points": limit_cycle_points,
            }
        target_w = np.asarray(limit_cycle_points["w_points"], dtype=float)

    P_selected = _interp_complex_curve(w_grid, P_grid, target_w)
    coherence_selected = np.interp(target_w, w_grid, coherence_grid)
    band_mask = (target_w >= selection_w_min) & (target_w <= selection_w_max)
    if not np.any(band_mask):
        band_mask = np.ones_like(target_w, dtype=bool)
    selected_mask = band_mask
    selected_coherence_for_stats = np.asarray(coherence_selected[selected_mask], dtype=float)
    high_coherence_points = int(np.sum(selected_mask & (coherence_selected >= coherence_threshold)))
    usable_points = int(np.sum(selected_mask))
    mean_coherence = float(np.mean(selected_coherence_for_stats)) if len(selected_coherence_for_stats) else 0.0
    selected_w = np.asarray(target_w[selected_mask], dtype=float)
    selected_P = np.asarray(P_selected[selected_mask], dtype=complex)
    selected_coherence = np.asarray(coherence_selected[selected_mask], dtype=float)
    return {
        "ok": bool(mean_coherence >= mean_coherence_min and usable_points >= usable_points_min),
        "reason": None if (mean_coherence >= mean_coherence_min and usable_points >= usable_points_min) else "low_coherence",
        "coherence": mean_coherence,
        "usable_points": usable_points,
        "high_coherence_points": high_coherence_points,
        "w": selected_w,
        "P_hat": selected_P,
        "coherence_curve": selected_coherence,
        "w_full": np.asarray(w_grid, dtype=float),
        "P_hat_full": np.asarray(P_grid, dtype=complex),
        "coherence_full": np.asarray(coherence_grid, dtype=float),
        "nperseg_used": int(nperseg_used),
        "oscillation": oscillation,
        "fundamental": fundamental,
        "target_w": np.asarray(target_w, dtype=float),
    }


def generate_frequency_candidates(
    identification_result: dict,
    baseline_gains,
    rng: np.random.Generator,
    *,
    candidates_per_style: int,
    kp_range,
    ki_range,
    kd_range,
    pid_filter_n: float = 20.0,
    margin_design: dict | None = None,
    su_templates=(
        ("conservative", 0.18, 15.00),
        ("conservative", 0.18, 10.00),
        ("conservative", 0.20, 10.00),
        ("conservative", 0.20, 7.00),
        ("conservative", 0.22, 12.00),
        ("conservative", 0.22, 10.00),
        ("conservative", 0.22, 8.00),
        ("balanced", 0.22, 15.00),
        ("balanced", 0.22, 10.00),
        ("balanced", 0.25, 8.00),
        ("balanced", 0.28, 6.00),
        ("aggressive", 0.25, 6.00),
        ("aggressive", 0.28, 8.00),
        ("aggressive", 0.28, 10.00),
        ("aggressive", 0.28, 15.00),
    ),
) -> list[dict]:
    baseline = np.asarray(baseline_gains, dtype=np.float32)
    style_labels = tuple(dict.fromkeys(str(item[0]) for item in su_templates))
    if not identification_result.get("ok", False):
        return _fallback_frequency_candidates(
            baseline=baseline,
            rng=rng,
            style_labels=style_labels,
            candidates_per_style=candidates_per_style,
            kp_range=kp_range,
            ki_range=ki_range,
            kd_range=kd_range,
            reason=str(identification_result.get("reason", "identification_failed")),
            coherence=identification_result.get("coherence"),
        )

    candidates = fit_frequency_pid_candidates(
        identification_result["w"],
        identification_result["P_hat"],
        identification_result["coherence_curve"],
        bounds={"Kp": kp_range, "Ki": ki_range, "Kd": kd_range},
        su_templates=su_templates,
        pid_N=pid_filter_n,
        margin_design=margin_design,
    )
    if not candidates:
        failure_reasons = getattr(fit_frequency_pid_candidates, "last_failure_reasons", {})
        reason = "fit_failed"
        if failure_reasons:
            template_reason = next(iter(failure_reasons.values()))
            reason = f"fit_failed:{template_reason}"
        return _fallback_frequency_candidates(
            baseline=baseline,
            rng=rng,
            style_labels=style_labels,
            candidates_per_style=candidates_per_style,
            kp_range=kp_range,
            ki_range=ki_range,
            kd_range=kd_range,
            reason=reason,
            coherence=identification_result.get("coherence"),
        )

    selected: list[dict] = []
    for item in candidates:
        selected.append(
            {
                "gains": np.asarray(item["gains"], dtype=np.float32),
                "ms": item["ms"],
                "mt": item["mt"],
                "coherence": identification_result.get("coherence"),
                "fit_residual": float(item["fit_residual"]),
                "score": float(item.get("total_fit_residual", item["fit_residual"])),
                "source": "frequency",
                "style_label": str(item["style_label"]),
                "beta": float(item["beta"]),
                "tau_cl": float(item["tau_cl"]),
                "margin_enabled": bool(item.get("margin_enabled", False)),
                "phase_margin_deg": item.get("phase_margin_deg"),
                "gain_margin": item.get("gain_margin"),
                "wg": item.get("wg"),
                "wp": item.get("wp"),
                "margin_residual": item.get("margin_residual"),
                "total_fit_residual": item.get("total_fit_residual"),
                "achieved_phase_margin_deg": item.get("achieved_phase_margin_deg"),
                "achieved_gain_margin": item.get("achieved_gain_margin"),
                "kd_target": item.get("kd_target"),
                "kd_weight": item.get("kd_weight"),
                "ki_kp_ratio_target": item.get("ki_kp_ratio_target"),
                "ki_kp_ratio_weight": item.get("ki_kp_ratio_weight"),
                "achieved_ki_kp_ratio": item.get("achieved_ki_kp_ratio"),
            }
        )

    for style_label in style_labels:
        style_count = sum(1 for item in selected if item["style_label"] == style_label)
        if style_count >= candidates_per_style:
            continue
        selected.extend(
            _fallback_frequency_candidates(
                baseline=baseline,
                rng=rng,
                style_labels=(style_label,),
                candidates_per_style=candidates_per_style - style_count,
                kp_range=kp_range,
                ki_range=ki_range,
                kd_range=kd_range,
                reason="pad",
                coherence=identification_result.get("coherence"),
            )
        )
    return selected


def fit_frequency_pid_candidates(
    w_use: np.ndarray,
    P_use: np.ndarray,
    coh_use: np.ndarray,
    *,
    bounds,
    su_templates,
    pid_N: float,
    margin_design: dict | None = None,
) -> list[dict]:
    if len(w_use) < 3:
        return []

    candidates: list[dict] = []
    failure_reasons: dict[tuple[str, float, float], str] = {}
    Kdc = _estimate_kdc_from_lowfreq(P_use, w_use, q=0.5)
    for style_label, beta, tau_cl in su_templates:
        margin_targets = _build_margin_targets(
            w_use,
            P_use,
            coh_use,
            style_label=str(style_label),
            margin_design=margin_design,
        )
        res = fit_pid_from_multipoint(
            w_use,
            P_use,
            coh_use,
            beta=beta,
            tau_cl=tau_cl,
            Kdc=Kdc,
            pid_N=pid_N,
            bounds=bounds,
            margin_targets=margin_targets,
        )
        if res is None:
            failure_reasons[(str(style_label), float(beta), float(tau_cl))] = "unknown"
            continue
        if isinstance(res, dict) and not res.get("ok", False):
            failure_reasons[(str(style_label), float(beta), float(tau_cl))] = str(res.get("reason", "unknown"))
            continue
        kp, ki, kd, fit_residual = res["kp"], res["ki"], res["kd"], res["fit_residual"]
        gains = _apply_style_gain_shaping(
            np.array([kp, ki, kd], dtype=np.float32),
            style_label=str(style_label),
            bounds=bounds,
        )
        candidates.append(
            {
                "gains": gains,
                "ms": None,
                "mt": None,
                "fit_residual": float(fit_residual),
                "total_fit_residual": float(res.get("total_fit_residual", fit_residual)),
                "margin_residual": res.get("margin_residual"),
                "margin_enabled": bool(margin_targets),
                "phase_margin_deg": res.get("phase_margin_deg"),
                "gain_margin": res.get("gain_margin"),
                "wg": res.get("wg"),
                "wp": res.get("wp"),
                "achieved_phase_margin_deg": res.get("achieved_phase_margin_deg"),
                "achieved_gain_margin": res.get("achieved_gain_margin"),
                "kd_target": res.get("kd_target"),
                "kd_weight": res.get("kd_weight"),
                "ki_kp_ratio_target": res.get("ki_kp_ratio_target"),
                "ki_kp_ratio_weight": res.get("ki_kp_ratio_weight"),
                "achieved_ki_kp_ratio": res.get("achieved_ki_kp_ratio"),
                "style_label": str(style_label),
                "beta": float(beta),
                "tau_cl": float(tau_cl),
            }
        )
    candidates.sort(key=lambda item: (item["style_label"], item["fit_residual"]))
    fit_frequency_pid_candidates.last_failure_reasons = failure_reasons
    return candidates


def _fallback_frequency_candidates(
    *,
    baseline: np.ndarray,
    rng: np.random.Generator,
    style_labels: tuple[str, ...],
    candidates_per_style: int,
    kp_range,
    ki_range,
    kd_range,
    reason: str,
    coherence: float | None = None,
) -> list[dict]:
    selected: list[dict] = []
    for style_label in style_labels:
        base = _style_scaled_baseline(baseline, style_label=style_label)
        for rank in range(max(1, int(candidates_per_style))):
            if rank == 0:
                gains = base.copy()
            else:
                gains = base + np.array(
                    [rng.normal(0.0, 0.45), rng.normal(0.0, 0.12), rng.normal(0.0, 0.18)],
                    dtype=np.float32,
                )
            gains[0] = np.clip(gains[0], *kp_range)
            gains[1] = np.clip(gains[1], *ki_range)
            gains[2] = np.clip(gains[2], *kd_range)
            selected.append(
                {
                    "gains": gains.astype(np.float32),
                    "ms": None,
                    "mt": None,
                    "coherence": coherence,
                    "fit_residual": None,
                    "score": 1.0 + rank,
                    "source": reason,
                    "style_label": str(style_label),
                    "beta": None,
                    "tau_cl": None,
                }
            )
    return selected


def _style_scaled_baseline(baseline: np.ndarray, *, style_label: str) -> np.ndarray:
    base = np.asarray(baseline, dtype=np.float32).copy()
    if style_label == "conservative":
        base *= np.array([0.88, 0.68, 0.80], dtype=np.float32)
    elif style_label == "aggressive":
        base *= np.array([1.18, 1.45, 1.18], dtype=np.float32)
    else:
        base *= np.array([1.00, 1.00, 1.00], dtype=np.float32)
    return base


def _apply_style_gain_shaping(
    gains: np.ndarray,
    *,
    style_label: str,
    bounds,
) -> np.ndarray:
    shaped = np.asarray(gains, dtype=np.float32).copy()
    if style_label == "conservative":
        shaped *= np.array([0.45, 0.18, 0.70], dtype=np.float32)
    elif style_label == "aggressive":
        shaped *= np.array([0.75, 0.35, 0.90], dtype=np.float32)
    else:
        shaped *= np.array([0.60, 0.25, 0.80], dtype=np.float32)
    shaped[0] = np.clip(shaped[0], bounds["Kp"][0], bounds["Kp"][1])
    shaped[1] = np.clip(shaped[1], bounds["Ki"][0], bounds["Ki"][1])
    shaped[2] = np.clip(shaped[2], bounds["Kd"][0], bounds["Kd"][1])
    return shaped.astype(np.float32)


def estimate_plant_frf_iv_fft(
    u_plant: np.ndarray,
    y: np.ndarray,
    u_probe: np.ndarray,
    dt: float,
    nperseg: int = 128,
):
    freqs, Szz = _welch_auto(u_probe, dt=dt, nperseg=nperseg)
    _, Syy = _welch_auto(y, dt=dt, nperseg=nperseg)
    _, Suu = _welch_auto(u_plant, dt=dt, nperseg=nperseg)
    _, Syz = _welch_cross(y, u_probe, dt=dt, nperseg=nperseg)
    _, Suz = _welch_cross(u_plant, u_probe, dt=dt, nperseg=nperseg)

    P = Syz / (Suz + 1e-12)
    coh_yz = (np.abs(Syz) ** 2) / ((Syy + 1e-12) * (Szz + 1e-12))
    coh_uz = (np.abs(Suz) ** 2) / ((Suu + 1e-12) * (Szz + 1e-12))
    coherence = np.minimum(coh_yz, coh_uz)
    w = 2.0 * np.pi * freqs
    return w, P, coherence


def _welch_auto(x: np.ndarray, dt: float, nperseg: int):
    freqs, _, Pxx = _segment_spectra(x, x, dt=dt, nperseg=nperseg)
    return freqs, Pxx


def _welch_cross(x: np.ndarray, y: np.ndarray, dt: float, nperseg: int):
    freqs, Pxy, _ = _segment_spectra(x, y, dt=dt, nperseg=nperseg)
    return freqs, Pxy


def _segment_spectra(x: np.ndarray, y: np.ndarray, dt: float, nperseg: int):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nperseg = max(8, min(int(nperseg), len(x), len(y)))
    noverlap = nperseg // 2
    step = max(1, nperseg - noverlap)
    fs = 1.0 / dt
    window = np.hanning(nperseg)
    scale = fs * np.sum(window**2)
    freqs = np.fft.rfftfreq(nperseg, d=dt)

    auto = np.zeros(len(freqs), dtype=float)
    cross = np.zeros(len(freqs), dtype=complex)
    count = 0
    for start in range(0, len(x) - nperseg + 1, step):
        xs = x[start : start + nperseg]
        ys = y[start : start + nperseg]
        xs = (xs - np.mean(xs)) * window
        ys = (ys - np.mean(ys)) * window
        X = np.fft.rfft(xs)
        Y = np.fft.rfft(ys)
        auto += (np.abs(X) ** 2) / scale
        cross += (X * np.conj(Y)) / scale
        count += 1

    if count == 0:
        xs = (x[-nperseg:] - np.mean(x[-nperseg:])) * window
        ys = (y[-nperseg:] - np.mean(y[-nperseg:])) * window
        X = np.fft.rfft(xs)
        Y = np.fft.rfft(ys)
        auto = (np.abs(X) ** 2) / scale
        cross = (X * np.conj(Y)) / scale
        count = 1

    return freqs, cross / count, auto / count


def _interp_complex_curve(freqs: np.ndarray, values: np.ndarray, target_freqs: np.ndarray) -> np.ndarray:
    freqs = np.asarray(freqs, dtype=float)
    values = np.asarray(values, dtype=complex)
    target_freqs = np.asarray(target_freqs, dtype=float)
    real_part = np.interp(target_freqs, freqs, np.real(values))
    imag_part = np.interp(target_freqs, freqs, np.imag(values))
    return np.asarray(real_part + 1j * imag_part, dtype=complex)


def _select_adaptive_frequency_points(
    *,
    w: np.ndarray,
    coherence: np.ndarray,
    w0: float,
    w_min: float,
    w_max: float,
    coherence_threshold: float,
    min_points: int,
    target_points: int,
) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    coherence = np.asarray(coherence, dtype=float)
    valid = np.isfinite(w) & np.isfinite(coherence) & (w > 0.0)
    if not np.any(valid):
        return np.array([], dtype=float)

    w_valid = w[valid]
    coh_valid = coherence[valid]
    band_mask = (w_valid >= w_min) & (w_valid <= w_max)
    if not np.any(band_mask):
        band_mask = np.ones_like(w_valid, dtype=bool)
    w_band = w_valid[band_mask]
    coh_band = coh_valid[band_mask]
    if len(w_band) == 0:
        return np.array([], dtype=float)

    w_pool = w_band
    coh_pool = coh_band

    if len(w_pool) <= target_points:
        return np.asarray(np.sort(w_pool), dtype=float)

    n_bins = min(int(target_points), len(w_pool))
    log_w = np.log(w_pool)
    bin_edges = np.linspace(np.min(log_w), np.max(log_w), n_bins + 1)
    selected_idx: list[int] = []
    for bin_idx in range(n_bins):
        if bin_idx == n_bins - 1:
            in_bin = (log_w >= bin_edges[bin_idx]) & (log_w <= bin_edges[bin_idx + 1])
        else:
            in_bin = (log_w >= bin_edges[bin_idx]) & (log_w < bin_edges[bin_idx + 1])
        if not np.any(in_bin):
            continue
        local_idx = np.where(in_bin)[0]
        best_local = local_idx[int(np.argmax(coh_pool[local_idx]))]
        selected_idx.append(int(best_local))

    anchor_targets = np.asarray(
        [anchor for anchor in (0.5 * w0, w0, 2.0 * w0, 4.0 * w0) if np.isfinite(anchor) and anchor > 0.0],
        dtype=float,
    )
    for anchor in anchor_targets:
        nearest = int(np.argmin(np.abs(w_pool - anchor)))
        selected_idx.append(nearest)

    selected_idx = sorted(set(selected_idx))
    if len(selected_idx) < min_points:
        remaining = [idx for idx in np.argsort(-coh_pool) if int(idx) not in selected_idx]
        selected_idx.extend(int(idx) for idx in remaining[: max(0, min_points - len(selected_idx))])
        selected_idx = sorted(set(selected_idx))

    if len(selected_idx) > target_points:
        selected_idx = sorted(selected_idx, key=lambda idx: float(coh_pool[idx]), reverse=True)[:target_points]
        selected_idx.sort()

    return np.asarray(np.sort(w_pool[selected_idx]), dtype=float)


def _estimate_kdc_from_lowfreq(P_use, w_use, q=0.5):
    idx_sorted = np.argsort(w_use)
    idx_low = idx_sorted[: max(3, min(8, len(idx_sorted)))]
    mags = np.abs(P_use[idx_low])
    return max(float(np.quantile(mags, q)), 1e-6)


def _build_margin_targets(
    w_arr,
    P_arr,
    coh_arr,
    *,
    style_label: str,
    margin_design: dict | None,
) -> list[dict]:
    if not margin_design or not bool(margin_design.get("enabled", False)):
        return []

    w = np.asarray(w_arr, dtype=float)
    P = np.asarray(P_arr, dtype=complex)
    coh = np.asarray(coh_arr, dtype=float)
    valid = np.isfinite(w) & (w > 0.0) & np.isfinite(np.real(P)) & np.isfinite(np.imag(P)) & np.isfinite(coh)
    w = w[valid]
    P = P[valid]
    coh = np.clip(coh[valid], 1e-3, 1.0)
    if len(w) < 2:
        return []

    defaults = _style_margin_defaults(str(style_label), margin_design)
    phase_margin_deg = float(defaults["phase_margin_deg"])
    gain_margin = max(float(defaults["gain_margin"]), 1.01)
    margin_weight = max(float(defaults["margin_weight"]), 1e-6)
    wg = defaults.get("wg")
    wp = defaults.get("wp")
    if wg is None:
        wg = _frequency_at_quantile(w, float(defaults["wg_quantile"]))
    if wp is None:
        wp = _frequency_at_quantile(w, float(defaults["wp_quantile"]))
    wg = float(np.clip(float(wg), float(np.min(w)), float(np.max(w))))
    wp = float(np.clip(float(wp), float(np.min(w)), float(np.max(w))))
    if wp <= wg and len(w) >= 2:
        higher = np.asarray(sorted(float(x) for x in w if float(x) > wg), dtype=float)
        wp = float(higher[0]) if len(higher) else float(np.max(w))

    P_wg = _interp_complex_curve(w, P, np.asarray([wg], dtype=float))[0]
    P_wp = _interp_complex_curve(w, P, np.asarray([wp], dtype=float))[0]
    coh_wg = float(np.interp(wg, w, coh))
    coh_wp = float(np.interp(wp, w, coh))
    if abs(P_wg) < 1e-12 or abs(P_wp) < 1e-12:
        return []

    phase_margin_rad = np.deg2rad(phase_margin_deg)
    L_wg = np.exp(1j * (-np.pi + phase_margin_rad))
    L_wp = complex(-1.0 / gain_margin, 0.0)
    C_wg = L_wg / (P_wg + 1e-12)
    C_wp = L_wp / (P_wp + 1e-12)

    targets = [
        {
            "kind": "phase_margin",
            "w": wg,
            "C_target": C_wg,
            "L_target": L_wg,
            "weight": margin_weight * max(coh_wg, 0.05),
            "phase_margin_deg": phase_margin_deg,
            "gain_margin": gain_margin,
        },
        {
            "kind": "gain_margin",
            "w": wp,
            "C_target": C_wp,
            "L_target": L_wp,
            "weight": margin_weight * max(coh_wp, 0.05),
            "phase_margin_deg": phase_margin_deg,
            "gain_margin": gain_margin,
        },
    ]
    kd_target = margin_design.get("kd_target")
    kd_weight = float(margin_design.get("kd_weight", 0.0))
    if kd_target is not None and kd_weight > 0.0:
        targets.append(
            {
                "kind": "kd_prior",
                "kd_target": float(kd_target),
                "weight": kd_weight,
            }
        )
    ki_kp_ratio_target = margin_design.get("ki_kp_ratio_target")
    ki_kp_ratio_weight = float(margin_design.get("ki_kp_ratio_weight", 0.0))
    if ki_kp_ratio_target is not None and ki_kp_ratio_weight > 0.0:
        targets.append(
            {
                "kind": "ki_kp_ratio_prior",
                "ki_kp_ratio_target": max(float(ki_kp_ratio_target), 0.0),
                "weight": ki_kp_ratio_weight,
            }
        )
    return targets


def _style_margin_defaults(style_label: str, margin_design: dict) -> dict:
    if style_label == "conservative":
        phase_default = 70.0
        gain_default = 4.0
        wg_quantile_default = 0.35
        wp_quantile_default = 0.80
    elif style_label == "aggressive":
        phase_default = 50.0
        gain_default = 2.2
        wg_quantile_default = 0.55
        wp_quantile_default = 0.88
    else:
        phase_default = 60.0
        gain_default = 3.0
        wg_quantile_default = 0.45
        wp_quantile_default = 0.84

    return {
        "phase_margin_deg": margin_design.get("phase_margin_deg", phase_default),
        "gain_margin": margin_design.get("gain_margin", gain_default),
        "margin_weight": margin_design.get("margin_weight", 2.0),
        "wg_quantile": margin_design.get("wg_quantile", wg_quantile_default),
        "wp_quantile": margin_design.get("wp_quantile", wp_quantile_default),
        "wg": margin_design.get("wg"),
        "wp": margin_design.get("wp"),
    }


def _frequency_at_quantile(w_arr, q: float) -> float:
    w = np.asarray(w_arr, dtype=float)
    w = np.asarray(sorted(float(x) for x in w if np.isfinite(x) and float(x) > 0.0), dtype=float)
    if len(w) == 0:
        return 1.0
    q = float(np.clip(q, 0.0, 1.0))
    return float(np.quantile(w, q))


def _pid_basis_at_w(w, pid_N: float) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    inv_s = 1.0 / (1j * w)
    phi_d = (1j * w) / (1.0 + (1j * w) / float(pid_N))
    return np.column_stack([np.ones_like(w, dtype=complex), inv_s, phi_d])


def fit_pid_from_multipoint(
    w_arr,
    P_arr,
    coh_arr,
    beta,
    tau_cl,
    Kdc,
    pid_N=20.0,
    bounds=None,
    margin_targets: list[dict] | None = None,
):
    w = np.asarray(w_arr, dtype=float)
    P = np.asarray(P_arr, dtype=complex)
    coh = np.asarray(coh_arr, dtype=float)
    s = 1j * w

    Su_target = (s * (tau_cl / beta) + 1.0) / (Kdc * (s * tau_cl + 1.0))
    Td = Su_target * P
    mask = np.isfinite(w) & np.isfinite(coh) & np.isfinite(np.real(Td)) & np.isfinite(np.imag(Td))
    if np.sum(mask) < 3:
        return {"ok": False, "reason": "too_few_fit_points"}

    w_use = w[mask]
    P_use = P[mask]
    coh_use = np.clip(coh[mask], 1e-3, 1.0)
    Td_use = Td[mask]
    if np.any(np.abs(1.0 - Td_use) < 1e-6):
        return {"ok": False, "reason": "td_near_one"}
    Ld = Td_use / (1.0 - Td_use)
    C_req = Ld / (P_use + 1e-12)
    if not np.all(np.isfinite(np.real(C_req))) or not np.all(np.isfinite(np.imag(C_req))):
        return {"ok": False, "reason": "invalid_c_req"}

    basis = _pid_basis_at_w(w_use, pid_N)

    A_re = np.real(basis)
    A_im = np.imag(basis)
    b_re = np.real(C_req)
    b_im = np.imag(C_req)

    weights = np.clip(coh_use, 1e-3, 1.0)
    W = np.sqrt(weights)
    A_parts = [A_re * W[:, None], A_im * W[:, None]]
    b_parts = [b_re * W, b_im * W]

    clean_margin_targets = []
    if margin_targets:
        for target in margin_targets:
            kind = str(target.get("kind", ""))
            target_weight = float(target.get("weight", 1.0))
            if kind == "kd_prior":
                Wm = np.sqrt(max(target_weight, 1e-6))
                A_parts.append(np.asarray([[0.0, 0.0, 1.0]], dtype=float) * Wm)
                b_parts.append(np.asarray([float(target.get("kd_target", 0.0)) * Wm], dtype=float))
                clean_margin_targets.append(target)
                continue
            if kind == "ki_kp_ratio_prior":
                ratio_target = max(float(target.get("ki_kp_ratio_target", 0.0)), 0.0)
                Wm = np.sqrt(max(target_weight, 1e-6))
                A_parts.append(np.asarray([[-ratio_target, 1.0, 0.0]], dtype=float) * Wm)
                b_parts.append(np.asarray([0.0], dtype=float))
                clean_margin_targets.append(target)
                continue
            wm = float(target.get("w", 0.0))
            C_target = complex(target.get("C_target", 0.0 + 0.0j))
            if not (np.isfinite(wm) and wm > 0.0 and np.isfinite(C_target.real) and np.isfinite(C_target.imag)):
                continue
            basis_margin = _pid_basis_at_w(np.asarray([wm], dtype=float), pid_N)[0]
            Wm = np.sqrt(max(target_weight, 1e-6))
            A_parts.append(np.real(basis_margin).reshape(1, -1) * Wm)
            b_parts.append(np.asarray([C_target.real * Wm], dtype=float))
            A_parts.append(np.imag(basis_margin).reshape(1, -1) * Wm)
            b_parts.append(np.asarray([C_target.imag * Wm], dtype=float))
            clean_margin_targets.append(target)

    A = np.vstack(A_parts)
    b = np.concatenate(b_parts)

    x = _solve_nonnegative_least_squares_small(A, b)
    if x is None:
        return {"ok": False, "reason": "nnls_fail"}

    kp, ki, kd = float(x[0]), float(x[1]), float(x[2])
    if not (np.isfinite(kp) and np.isfinite(ki) and np.isfinite(kd)):
        return {"ok": False, "reason": "nonfinite_solution"}
    if bounds is not None:
        if not (bounds["Kp"][0] <= kp <= bounds["Kp"][1]):
            return {"ok": False, "reason": "kp_out_of_bounds"}
        if not (bounds["Ki"][0] <= ki <= bounds["Ki"][1]):
            return {"ok": False, "reason": "ki_out_of_bounds"}
        if not (bounds["Kd"][0] <= kd <= bounds["Kd"][1]):
            return {"ok": False, "reason": "kd_out_of_bounds"}

    C_fit = _pid_freq_response(kp, ki, kd, w_use, N=pid_N)
    fit_residual = float(np.mean(np.abs(C_fit - C_req) ** 2))
    margin_diagnostics = _evaluate_margin_targets(
        kp=kp,
        ki=ki,
        kd=kd,
        margin_targets=clean_margin_targets,
        pid_N=pid_N,
    )
    margin_residual = margin_diagnostics.get("margin_residual")
    total_fit_residual = float(fit_residual + (0.0 if margin_residual is None else margin_residual))
    return {
        "ok": True,
        "reason": None,
        "kp": kp,
        "ki": ki,
        "kd": kd,
        "fit_residual": fit_residual,
        "total_fit_residual": total_fit_residual,
        **margin_diagnostics,
    }


def _evaluate_margin_targets(
    *,
    kp: float,
    ki: float,
    kd: float,
    margin_targets: list[dict],
    pid_N: float,
) -> dict:
    if not margin_targets:
        return {
            "margin_residual": None,
            "phase_margin_deg": None,
            "gain_margin": None,
            "wg": None,
            "wp": None,
            "achieved_phase_margin_deg": None,
            "achieved_gain_margin": None,
            "kd_target": None,
            "kd_weight": None,
            "ki_kp_ratio_target": None,
            "ki_kp_ratio_weight": None,
            "achieved_ki_kp_ratio": None,
        }

    residual_terms = []
    diagnostics = {
        "margin_residual": None,
        "phase_margin_deg": None,
        "gain_margin": None,
        "wg": None,
        "wp": None,
        "achieved_phase_margin_deg": None,
        "achieved_gain_margin": None,
        "kd_target": None,
        "kd_weight": None,
        "ki_kp_ratio_target": None,
        "ki_kp_ratio_weight": None,
        "achieved_ki_kp_ratio": None,
    }
    for target in margin_targets:
        kind = str(target.get("kind", ""))
        if kind == "kd_prior":
            kd_target = float(target.get("kd_target", 0.0))
            residual_terms.append((float(kd) - kd_target) ** 2)
            diagnostics["kd_target"] = kd_target
            diagnostics["kd_weight"] = float(target.get("weight", 0.0))
            continue
        if kind == "ki_kp_ratio_prior":
            ratio_target = max(float(target.get("ki_kp_ratio_target", 0.0)), 0.0)
            achieved_ratio = float(ki) / max(float(kp), 1e-12)
            residual_terms.append((float(ki) - ratio_target * float(kp)) ** 2)
            diagnostics["ki_kp_ratio_target"] = ratio_target
            diagnostics["ki_kp_ratio_weight"] = float(target.get("weight", 0.0))
            diagnostics["achieved_ki_kp_ratio"] = achieved_ratio
            continue

        wm = float(target["w"])
        C_target = complex(target["C_target"])
        C_fit = complex(_pid_freq_response(kp, ki, kd, np.asarray([wm], dtype=float), N=pid_N)[0])
        residual_terms.append(abs(C_fit - C_target) ** 2)
        if kind == "phase_margin":
            L_target = complex(target.get("L_target", 0.0 + 0.0j))
            L_fit = C_fit * (L_target / (C_target + 1e-12))
            diagnostics["phase_margin_deg"] = float(target.get("phase_margin_deg"))
            diagnostics["wg"] = wm
            phase_margin_deg = float(180.0 + np.rad2deg(np.angle(L_fit)))
            if phase_margin_deg > 180.0:
                phase_margin_deg -= 360.0
            diagnostics["achieved_phase_margin_deg"] = phase_margin_deg
        elif kind == "gain_margin":
            L_target = complex(target.get("L_target", 0.0 + 0.0j))
            L_fit = C_fit * (L_target / (C_target + 1e-12))
            diagnostics["gain_margin"] = float(target.get("gain_margin"))
            diagnostics["wp"] = wm
            diagnostics["achieved_gain_margin"] = float(1.0 / max(abs(L_fit), 1e-12))

    diagnostics["margin_residual"] = float(np.mean(residual_terms)) if residual_terms else None
    return diagnostics


def _pid_freq_response(Kp, Ki, Kd, w, N=20.0):
    s = 1j * w
    return Kp + Ki / (s + 1e-12) + (Kd * s) / (1.0 + s / N)


def _solve_nonnegative_least_squares_small(A: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = int(A.shape[1])
    best_x = None
    best_residual = np.inf

    for mask_int in range(1, 1 << n):
        active = [idx for idx in range(n) if (mask_int >> idx) & 1]
        A_sub = A[:, active]
        try:
            x_sub, *_ = np.linalg.lstsq(A_sub, b, rcond=None)
        except np.linalg.LinAlgError:
            continue
        if np.any(~np.isfinite(x_sub)) or np.any(x_sub < -1e-10):
            continue
        x = np.zeros(n, dtype=float)
        x[active] = np.maximum(x_sub, 0.0)
        residual = float(np.linalg.norm(A @ x - b) ** 2)
        if residual < best_residual:
            best_residual = residual
            best_x = x

    if best_x is None:
        return None
    return best_x


def _fallback_frequency_action(
    *,
    baseline: np.ndarray,
    reason: str,
    coherence: float | None = None,
) -> dict:
    return {
        "gains": baseline.copy(),
        "ms": None,
        "mt": None,
        "coherence": coherence,
        "fit_residual": None,
        "score": 0.0,
        "source": reason,
        "beta": None,
        "tau_cl": None,
    }
