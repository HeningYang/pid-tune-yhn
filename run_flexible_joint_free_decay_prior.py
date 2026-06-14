from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from flexible_joint_env.dynamics import FlexibleJointDynamicsConfig, FlexibleJointPlant


@dataclass
class FlexibleJointFreeDecayConfig:
    dt: float = 0.001
    horizon_seconds: float = 10.0
    seed: int = 0

    initial_theta_l: float = 0.05
    initial_theta_l_dot: float = 0.0
    initial_theta_m: float = 0.0
    initial_theta_m_dot: float = 0.0
    constant_motor_torque: float = 0.0

    I_scale: float = 1.0
    J_scale: float = 1.0
    k_scale: float = 1.0
    m0gl_scale: float = 1.0
    process_noise_std: float = 0.0
    measurement_noise_std: float = 0.0

    min_peak_hz: float = 0.05
    max_peak_hz: float = 80.0
    flex_mode_min_hz: float = 2.0
    peak_separation_hz: float = 0.15
    num_peaks: int = 5

    out_dir: str = "artifacts/flexible_joint_free_decay_prior"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate flexible-joint dominant frequencies from a free-response "
            "experiment. This is a non-control prior diagnostic: it identifies "
            "rigid/flexible modal frequencies that can constrain later PID "
            "frequency-template fitting."
        )
    )
    parser.add_argument("--out-dir", type=str, default=FlexibleJointFreeDecayConfig.out_dir)
    parser.add_argument("--dt", type=float, default=FlexibleJointFreeDecayConfig.dt)
    parser.add_argument("--horizon-seconds", type=float, default=FlexibleJointFreeDecayConfig.horizon_seconds)
    parser.add_argument("--seed", type=int, default=FlexibleJointFreeDecayConfig.seed)
    parser.add_argument("--initial-theta-l", type=float, default=FlexibleJointFreeDecayConfig.initial_theta_l)
    parser.add_argument("--initial-theta-l-dot", type=float, default=FlexibleJointFreeDecayConfig.initial_theta_l_dot)
    parser.add_argument("--initial-theta-m", type=float, default=FlexibleJointFreeDecayConfig.initial_theta_m)
    parser.add_argument("--initial-theta-m-dot", type=float, default=FlexibleJointFreeDecayConfig.initial_theta_m_dot)
    parser.add_argument("--constant-motor-torque", type=float, default=FlexibleJointFreeDecayConfig.constant_motor_torque)
    parser.add_argument("--I-scale", type=float, default=FlexibleJointFreeDecayConfig.I_scale)
    parser.add_argument("--J-scale", type=float, default=FlexibleJointFreeDecayConfig.J_scale)
    parser.add_argument("--k-scale", type=float, default=FlexibleJointFreeDecayConfig.k_scale)
    parser.add_argument("--m0gl-scale", type=float, default=FlexibleJointFreeDecayConfig.m0gl_scale)
    parser.add_argument("--process-noise-std", type=float, default=FlexibleJointFreeDecayConfig.process_noise_std)
    parser.add_argument("--measurement-noise-std", type=float, default=FlexibleJointFreeDecayConfig.measurement_noise_std)
    parser.add_argument("--min-peak-hz", type=float, default=FlexibleJointFreeDecayConfig.min_peak_hz)
    parser.add_argument("--max-peak-hz", type=float, default=FlexibleJointFreeDecayConfig.max_peak_hz)
    parser.add_argument("--flex-mode-min-hz", type=float, default=FlexibleJointFreeDecayConfig.flex_mode_min_hz)
    parser.add_argument("--peak-separation-hz", type=float, default=FlexibleJointFreeDecayConfig.peak_separation_hz)
    parser.add_argument("--num-peaks", type=int, default=FlexibleJointFreeDecayConfig.num_peaks)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> FlexibleJointFreeDecayConfig:
    return FlexibleJointFreeDecayConfig(
        dt=float(args.dt),
        horizon_seconds=float(args.horizon_seconds),
        seed=int(args.seed),
        initial_theta_l=float(args.initial_theta_l),
        initial_theta_l_dot=float(args.initial_theta_l_dot),
        initial_theta_m=float(args.initial_theta_m),
        initial_theta_m_dot=float(args.initial_theta_m_dot),
        constant_motor_torque=float(args.constant_motor_torque),
        I_scale=float(args.I_scale),
        J_scale=float(args.J_scale),
        k_scale=float(args.k_scale),
        m0gl_scale=float(args.m0gl_scale),
        process_noise_std=float(args.process_noise_std),
        measurement_noise_std=float(args.measurement_noise_std),
        min_peak_hz=float(args.min_peak_hz),
        max_peak_hz=float(args.max_peak_hz),
        flex_mode_min_hz=float(args.flex_mode_min_hz),
        peak_separation_hz=float(args.peak_separation_hz),
        num_peaks=int(args.num_peaks),
        out_dir=str(args.out_dir),
    )


def run_free_response(config: FlexibleJointFreeDecayConfig) -> dict:
    rng = np.random.default_rng(config.seed)
    dynamics_config = FlexibleJointDynamicsConfig(
        dt=config.dt,
        I_scale=config.I_scale,
        J_scale=config.J_scale,
        k_scale=config.k_scale,
        m0gl_scale=config.m0gl_scale,
        disturbance_type="none",
        process_noise_std=config.process_noise_std,
    )
    plant = FlexibleJointPlant(dynamics_config)
    initial_state = np.array(
        [
            config.initial_theta_l,
            config.initial_theta_l_dot,
            config.initial_theta_m,
            config.initial_theta_m_dot,
        ],
        dtype=float,
    )
    state = plant.reset(state=initial_state, seed=config.seed)

    n_steps = int(round(config.horizon_seconds / config.dt))
    t = np.arange(n_steps, dtype=float) * config.dt
    state_hist = np.zeros((n_steps, 4), dtype=float)
    theta_l_measured = np.zeros(n_steps, dtype=float)
    flex_measured = np.zeros(n_steps, dtype=float)

    for idx in range(n_steps):
        state_hist[idx] = state
        theta_l_measured[idx] = float(state[0] + rng.normal(0.0, config.measurement_noise_std))
        flex_measured[idx] = float((state[0] - state[2]) + rng.normal(0.0, config.measurement_noise_std))
        state = plant.step(config.constant_motor_torque)

    return {
        "t": t,
        "state": state_hist,
        "theta_l": state_hist[:, 0],
        "theta_l_dot": state_hist[:, 1],
        "theta_m": state_hist[:, 2],
        "theta_m_dot": state_hist[:, 3],
        "theta_l_measured": theta_l_measured,
        "flex_deflection": state_hist[:, 0] - state_hist[:, 2],
        "flex_measured": flex_measured,
    }


def analyze_modal_frequency(signal: np.ndarray, config: FlexibleJointFreeDecayConfig) -> dict:
    freqs, mag = compute_fft_magnitude(
        signal=signal,
        dt=config.dt,
        min_hz=config.min_peak_hz,
        max_hz=config.max_peak_hz,
    )
    peaks = top_spectrum_peaks(
        freqs=freqs,
        mag=mag,
        num_peaks=config.num_peaks,
        min_separation_hz=config.peak_separation_hz,
    )
    dominant = peaks[0] if peaks else None
    return {
        "freqs_hz": freqs,
        "magnitude": mag,
        "peaks": peaks,
        "dominant_frequency_hz": None if dominant is None else dominant["frequency_hz"],
        "dominant_frequency_rad_s": None if dominant is None else 2.0 * np.pi * dominant["frequency_hz"],
    }


def compute_fft_magnitude(
    *,
    signal: np.ndarray,
    dt: float,
    min_hz: float,
    max_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(signal, dtype=float)
    if len(x) < 4:
        return np.array([], dtype=float), np.array([], dtype=float)

    x = x - np.mean(x)
    window = np.hanning(len(x))
    window_norm = max(float(np.sum(window)), 1e-12)
    spectrum = np.fft.rfft(x * window)
    freqs = np.fft.rfftfreq(len(x), d=dt)
    mag = 2.0 * np.abs(spectrum) / window_norm

    mask = (freqs >= float(min_hz)) & (freqs <= float(max_hz)) & np.isfinite(mag)
    return freqs[mask], mag[mask]


def top_spectrum_peaks(
    *,
    freqs: np.ndarray,
    mag: np.ndarray,
    num_peaks: int,
    min_separation_hz: float,
) -> list[dict]:
    if len(freqs) == 0:
        return []

    local_peak = np.zeros(len(freqs), dtype=bool)
    if len(freqs) > 2:
        local_peak[1:-1] = (mag[1:-1] >= mag[:-2]) & (mag[1:-1] >= mag[2:])
    else:
        local_peak[:] = True

    candidate_indices = np.where(local_peak)[0]
    if len(candidate_indices) == 0:
        candidate_indices = np.arange(len(freqs))

    selected: list[dict] = []
    for idx in sorted(candidate_indices, key=lambda i: float(mag[i]), reverse=True):
        freq = float(freqs[idx])
        if any(abs(freq - item["frequency_hz"]) < min_separation_hz for item in selected):
            continue
        selected.append(
            {
                "frequency_hz": freq,
                "frequency_rad_s": float(2.0 * np.pi * freq),
                "magnitude": float(mag[idx]),
            }
        )
        if len(selected) >= int(num_peaks):
            break
    return selected


def build_prior_constraints(load_analysis: dict, flex_analysis: dict, config: FlexibleJointFreeDecayConfig) -> dict:
    load_peaks = load_analysis["peaks"]
    flex_peaks = flex_analysis["peaks"]

    rigid_peak = next((peak for peak in load_peaks if peak["frequency_hz"] < config.flex_mode_min_hz), None)
    if rigid_peak is None and load_peaks:
        rigid_peak = load_peaks[0]

    flex_peak = next((peak for peak in flex_peaks if peak["frequency_hz"] >= config.flex_mode_min_hz), None)
    if flex_peak is None and flex_peaks:
        flex_peak = flex_peaks[0]

    flex_w = None if flex_peak is None else float(flex_peak["frequency_rad_s"])
    rigid_w = None if rigid_peak is None else float(rigid_peak["frequency_rad_s"])

    if flex_w is None:
        max_template_w = None
        avoid_band = None
    else:
        max_template_w = 0.25 * flex_w
        avoid_band = [0.75 * flex_w, 1.25 * flex_w]

    if rigid_w is None:
        fit_band = None
    else:
        lower = max(0.1, 0.4 * rigid_w)
        upper_from_rigid = max(3.0 * rigid_w, lower * 1.5)
        if max_template_w is not None:
            upper = min(max_template_w, upper_from_rigid)
        else:
            upper = upper_from_rigid
        fit_band = [float(lower), float(max(upper, lower * 1.2))]

    return {
        "rigid_mode": rigid_peak,
        "flex_mode": flex_peak,
        "recommended_template_fit_band_rad_s": fit_band,
        "recommended_max_crossover_rad_s": None if max_template_w is None else float(max_template_w),
        "recommended_avoid_band_around_flex_mode_rad_s": avoid_band,
        "interpretation": (
            "Use the low-frequency load mode to place tracking templates; keep PID "
            "crossover and fitting points comfortably below the flexible resonance. "
            "Free response identifies modal frequencies, not the full input-output FRF."
        ),
    }


def save_plot(rollout: dict, load_analysis: dict, flex_analysis: dict, constraints: dict, out_path: Path) -> None:
    t = rollout["t"]
    theta_l = rollout["theta_l"]
    theta_m = rollout["theta_m"]
    flex = rollout["flex_deflection"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Flexible-Joint Free-Response Frequency Prior Diagnostic", fontsize=14)

    axes[0, 0].plot(t, theta_l, color="#0072B2", linewidth=1.8, label="theta_l load")
    axes[0, 0].plot(t, theta_m, color="#D55E00", linewidth=1.4, label="theta_m motor")
    axes[0, 0].set_xlabel("time (s)")
    axes[0, 0].set_ylabel("angle (rad)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc="best")

    axes[1, 0].plot(t, flex, color="#CC79A7", linewidth=1.6, label="theta_l - theta_m")
    axes[1, 0].axhline(0.0, color="#000000", linewidth=0.8, alpha=0.5)
    axes[1, 0].set_xlabel("time (s)")
    axes[1, 0].set_ylabel("elastic deflection (rad)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc="best")

    axes[0, 1].plot(load_analysis["freqs_hz"], load_analysis["magnitude"], color="#0072B2", linewidth=1.6)
    axes[0, 1].set_title("Load angle spectrum")
    axes[0, 1].set_xlabel("frequency (Hz)")
    axes[0, 1].set_ylabel("magnitude")
    axes[0, 1].grid(True, alpha=0.3)
    mark_peaks(axes[0, 1], load_analysis["peaks"][:3])

    axes[1, 1].plot(flex_analysis["freqs_hz"], flex_analysis["magnitude"], color="#CC79A7", linewidth=1.6)
    axes[1, 1].set_title("Elastic deflection spectrum")
    axes[1, 1].set_xlabel("frequency (Hz)")
    axes[1, 1].set_ylabel("magnitude")
    axes[1, 1].grid(True, alpha=0.3)
    mark_peaks(axes[1, 1], flex_analysis["peaks"][:3])

    flex_mode = constraints.get("flex_mode")
    if flex_mode is not None:
        axes[1, 1].axvline(float(flex_mode["frequency_hz"]), color="#000000", linestyle=":", linewidth=1.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def mark_peaks(ax, peaks: list[dict]) -> None:
    for peak in peaks:
        f = float(peak["frequency_hz"])
        m = float(peak["magnitude"])
        ax.scatter([f], [m], color="#000000", s=18, zorder=5)
        ax.annotate(
            f"{f:.2f} Hz",
            xy=(f, m),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )


def json_ready_analysis(analysis: dict) -> dict:
    return {
        "dominant_frequency_hz": analysis["dominant_frequency_hz"],
        "dominant_frequency_rad_s": analysis["dominant_frequency_rad_s"],
        "peaks": analysis["peaks"],
    }


def main() -> None:
    config = build_config(parse_args())
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rollout = run_free_response(config)
    load_analysis = analyze_modal_frequency(rollout["theta_l_measured"], config)
    flex_analysis = analyze_modal_frequency(rollout["flex_measured"], config)
    constraints = build_prior_constraints(load_analysis, flex_analysis, config)

    plot_path = out_dir / "flexible_joint_free_decay_prior.png"
    save_plot(rollout, load_analysis, flex_analysis, constraints, plot_path)

    summary = {
        "object_definition": {
            "input": "none during free response, optional constant motor torque only",
            "observed_outputs": ["theta_l", "theta_m", "theta_l - theta_m"],
            "purpose": "identify dominant rigid/flexible frequencies for frequency-prior PID constraints",
        },
        "config": asdict(config),
        "model_note": (
            "The current flexible_joint_env dynamics has no explicit viscous damping term. "
            "This experiment is therefore closer to a free-response modal-frequency "
            "diagnostic than a physically damped free-decay test."
        ),
        "load_angle_frequency_analysis": json_ready_analysis(load_analysis),
        "elastic_deflection_frequency_analysis": json_ready_analysis(flex_analysis),
        "frequency_prior_constraints": constraints,
        "plot_path": str(plot_path),
    }
    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Flexible Joint Free-Response Frequency Prior ===")
    print(f"Initial state: theta_l={config.initial_theta_l}, theta_m={config.initial_theta_m}")
    print("Load angle peaks:")
    for peak in load_analysis["peaks"][:3]:
        print(f"  {peak['frequency_hz']:.4f} Hz ({peak['frequency_rad_s']:.4f} rad/s), mag={peak['magnitude']:.6g}")
    print("Elastic deflection peaks:")
    for peak in flex_analysis["peaks"][:3]:
        print(f"  {peak['frequency_hz']:.4f} Hz ({peak['frequency_rad_s']:.4f} rad/s), mag={peak['magnitude']:.6g}")
    print(f"Recommended fit band rad/s: {constraints['recommended_template_fit_band_rad_s']}")
    print(f"Recommended max crossover rad/s: {constraints['recommended_max_crossover_rad_s']}")
    print(f"Saved plot: {plot_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
