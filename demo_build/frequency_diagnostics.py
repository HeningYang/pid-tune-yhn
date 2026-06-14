from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .frequency_candidates import estimate_plant_frf_iv_fft


@dataclass
class CandidateConsistency:
    count_change: int
    centroid_distance: float
    spread_distance: float
    stable: bool


@dataclass
class FrequencyTrustReport:
    trusted: bool
    reason: str
    mean_coherence: float
    usable_points: int
    total_band_points: int
    frf_smooth: bool
    candidate_consistent: bool
    coherence_ok: bool
    points_ok: bool
    logmag_jump_ratio: float
    phase_jump_ratio: float
    max_logmag_step: float
    max_phase_step: float
    candidate_count: int
    count_change: int | None
    centroid_distance: float | None
    spread_distance: float | None


def assess_frequency_identification_trust(
    warmup_rollout: dict,
    *,
    current_candidates: list[dict] | None = None,
    previous_candidates: list[dict] | None = None,
    dt: float = 0.1,
    nperseg: int = 128,
    w_min: float = 0.2,
    w_max: float = 25.0,
    coherence_threshold: float = 0.6,
    usable_points_min: int = 10,
    logmag_jump_ratio_max: float = 8.0,
    phase_jump_ratio_max: float = 8.0,
    max_logmag_step_max: float = 2.5,
    max_phase_step_max: float = np.pi,
    kp_range: tuple[float, float] = (0.0, 15.0),
    ki_range: tuple[float, float] = (0.0, 15.0),
    kd_range: tuple[float, float] = (0.0, 10.0),
    candidate_count_change_max: int = 3,
    candidate_centroid_distance_max: float = 0.35,
    candidate_spread_distance_max: float = 0.35,
) -> FrequencyTrustReport:
    u_probe = np.asarray(warmup_rollout.get("u_probe", []), dtype=float)
    u_plant = np.asarray(warmup_rollout.get("u_plant", []), dtype=float)
    y = np.asarray(warmup_rollout.get("y", []), dtype=float)

    if len(u_probe) < 16 or np.std(u_probe) < 1e-6:
        return FrequencyTrustReport(
            trusted=False,
            reason="probe_small",
            mean_coherence=0.0,
            usable_points=0,
            total_band_points=0,
            frf_smooth=False,
            candidate_consistent=previous_candidates is None,
            coherence_ok=False,
            points_ok=False,
            logmag_jump_ratio=np.inf,
            phase_jump_ratio=np.inf,
            max_logmag_step=np.inf,
            max_phase_step=np.inf,
            candidate_count=len(current_candidates or []),
            count_change=None,
            centroid_distance=None,
            spread_distance=None,
        )

    w, P_hat, coherence = estimate_plant_frf_iv_fft(
        u_plant=u_plant,
        y=y,
        u_probe=u_probe,
        dt=dt,
        nperseg=nperseg,
    )
    band_mask = (w >= w_min) & (w <= w_max) & np.isfinite(np.abs(P_hat)) & np.isfinite(coherence)
    usable_mask = band_mask & (coherence >= coherence_threshold)

    mean_coherence = float(np.mean(coherence[band_mask])) if np.any(band_mask) else 0.0
    usable_points = int(np.sum(usable_mask))
    total_band_points = int(np.sum(band_mask))
    coherence_ok = mean_coherence >= coherence_threshold
    points_ok = usable_points >= usable_points_min

    smoothness = assess_frf_smoothness(w[band_mask], P_hat[band_mask])
    frf_smooth = (
        smoothness["logmag_jump_ratio"] <= logmag_jump_ratio_max
        and smoothness["phase_jump_ratio"] <= phase_jump_ratio_max
        and smoothness["max_logmag_step"] <= max_logmag_step_max
        and smoothness["max_phase_step"] <= max_phase_step_max
    )

    if previous_candidates is None:
        consistency = CandidateConsistency(
            count_change=0,
            centroid_distance=0.0,
            spread_distance=0.0,
            stable=True,
        )
    else:
        consistency = assess_candidate_consistency(
            current_candidates=current_candidates or [],
            previous_candidates=previous_candidates,
            kp_range=kp_range,
            ki_range=ki_range,
            kd_range=kd_range,
            candidate_count_change_max=candidate_count_change_max,
            candidate_centroid_distance_max=candidate_centroid_distance_max,
            candidate_spread_distance_max=candidate_spread_distance_max,
        )

    trusted = coherence_ok and points_ok and frf_smooth and consistency.stable
    reason_parts = []
    if not coherence_ok:
        reason_parts.append("low_mean_coherence")
    if not points_ok:
        reason_parts.append("few_usable_points")
    if not frf_smooth:
        reason_parts.append("frf_spiky")
    if not consistency.stable:
        reason_parts.append("candidate_unstable")
    reason = "ok" if trusted else ",".join(reason_parts)

    return FrequencyTrustReport(
        trusted=trusted,
        reason=reason,
        mean_coherence=mean_coherence,
        usable_points=usable_points,
        total_band_points=total_band_points,
        frf_smooth=frf_smooth,
        candidate_consistent=consistency.stable,
        coherence_ok=coherence_ok,
        points_ok=points_ok,
        logmag_jump_ratio=smoothness["logmag_jump_ratio"],
        phase_jump_ratio=smoothness["phase_jump_ratio"],
        max_logmag_step=smoothness["max_logmag_step"],
        max_phase_step=smoothness["max_phase_step"],
        candidate_count=len(current_candidates or []),
        count_change=consistency.count_change,
        centroid_distance=consistency.centroid_distance,
        spread_distance=consistency.spread_distance,
    )


def assess_frf_smoothness(w: np.ndarray, P_hat: np.ndarray) -> dict[str, float]:
    w = np.asarray(w, dtype=float)
    P_hat = np.asarray(P_hat, dtype=complex)
    if len(w) < 3:
        return {
            "logmag_jump_ratio": np.inf,
            "phase_jump_ratio": np.inf,
            "max_logmag_step": np.inf,
            "max_phase_step": np.inf,
        }

    logmag = np.log(np.abs(P_hat) + 1e-12)
    phase = np.unwrap(np.angle(P_hat))
    d_logmag = np.diff(logmag)
    d_phase = np.diff(phase)

    median_logmag = float(np.median(np.abs(d_logmag)) + 1e-12)
    median_phase = float(np.median(np.abs(d_phase)) + 1e-12)
    max_logmag_step = float(np.max(np.abs(d_logmag)))
    max_phase_step = float(np.max(np.abs(d_phase)))

    return {
        "logmag_jump_ratio": float(max_logmag_step / median_logmag),
        "phase_jump_ratio": float(max_phase_step / median_phase),
        "max_logmag_step": max_logmag_step,
        "max_phase_step": max_phase_step,
    }


def assess_candidate_consistency(
    *,
    current_candidates: list[dict],
    previous_candidates: list[dict],
    kp_range: tuple[float, float],
    ki_range: tuple[float, float],
    kd_range: tuple[float, float],
    candidate_count_change_max: int = 3,
    candidate_centroid_distance_max: float = 0.35,
    candidate_spread_distance_max: float = 0.35,
) -> CandidateConsistency:
    current = _extract_gain_matrix(current_candidates)
    previous = _extract_gain_matrix(previous_candidates)
    if len(current) == 0 or len(previous) == 0:
        return CandidateConsistency(
            count_change=abs(len(current) - len(previous)),
            centroid_distance=np.inf,
            spread_distance=np.inf,
            stable=False,
        )

    current_n = _normalize_gains(current, kp_range, ki_range, kd_range)
    previous_n = _normalize_gains(previous, kp_range, ki_range, kd_range)

    current_centroid = np.mean(current_n, axis=0)
    previous_centroid = np.mean(previous_n, axis=0)
    current_spread = np.std(current_n, axis=0)
    previous_spread = np.std(previous_n, axis=0)

    count_change = abs(len(current) - len(previous))
    centroid_distance = float(np.linalg.norm(current_centroid - previous_centroid))
    spread_distance = float(np.linalg.norm(current_spread - previous_spread))
    stable = (
        count_change <= candidate_count_change_max
        and centroid_distance <= candidate_centroid_distance_max
        and spread_distance <= candidate_spread_distance_max
    )
    return CandidateConsistency(
        count_change=count_change,
        centroid_distance=centroid_distance,
        spread_distance=spread_distance,
        stable=stable,
    )


def _extract_gain_matrix(candidates: list[dict]) -> np.ndarray:
    if not candidates:
        return np.zeros((0, 3), dtype=float)
    return np.asarray([np.asarray(item["gains"], dtype=float) for item in candidates], dtype=float)


def _normalize_gains(
    gains: np.ndarray,
    kp_range: tuple[float, float],
    ki_range: tuple[float, float],
    kd_range: tuple[float, float],
) -> np.ndarray:
    lower = np.array([kp_range[0], ki_range[0], kd_range[0]], dtype=float)
    upper = np.array([kp_range[1], ki_range[1], kd_range[1]], dtype=float)
    scale = np.maximum(upper - lower, 1e-12)
    return (gains - lower) / scale
