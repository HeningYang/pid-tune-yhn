from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from quadcopter_env import (
    CascadePIDGains,
    QuadcopterRolloutConfig,
    rollout_with_static_pid,
)


def main() -> None:
    rollout = rollout_with_static_pid(
        gains=CascadePIDGains(),
        rollout_config=QuadcopterRolloutConfig(
            #trajectory="point",
            trajectory = "sine",
            horizon_seconds=10.0,
            dt=0.01,
            disturbance_scale=0.0,
            uncertainty=False,
        ),
        seed=0,
    )

    print("Trajectory:", rollout["trajectory"])
    print("Position RMSE [z, x, y]:", rollout["position_rmse"])
    print("Attitude RMSE [phi, theta, psi]:", rollout["attitude_rmse"])
    print("Terminal position error [z, x, y]:", rollout["terminal_position_error"])
    print("Max abs control [u1, u2, u3, u4]:", rollout["max_abs_control"])

    out_dir = Path("artifacts/quadcopter_static_pid")
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = save_rollout_figures(rollout, out_dir)
    for path in saved_paths:
        print("Saved plot:", path)


def save_rollout_figures(rollout: dict, out_dir: Path) -> list[Path]:
    t = np.asarray(rollout["t"], dtype=float)
    state = np.asarray(rollout["state"], dtype=float)[1:, :12]
    desired = np.asarray(rollout["desired_state"], dtype=float)
    control = np.asarray(rollout["control"], dtype=float)
    aux = np.asarray(rollout["aux_commands"], dtype=float)
    saved_paths: list[Path] = []

    overview_path = out_dir / "overview.png"
    fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)
    fig.suptitle(f"Quadcopter Static PID Rollout ({rollout['trajectory']})", fontsize=14)

    axes[0].plot(t, desired[:, 6], "g--", linewidth=2, label="z_d")
    axes[0].plot(t, state[:, 6], "b", linewidth=2, label="z")
    axes[0].plot(t, desired[:, 8], "r--", linewidth=1.5, label="x_d")
    axes[0].plot(t, state[:, 8], "r", linewidth=2, alpha=0.8, label="x")
    axes[0].plot(t, desired[:, 10], "m--", linewidth=1.5, label="y_d")
    axes[0].plot(t, state[:, 10], "m", linewidth=2, alpha=0.8, label="y")
    axes[0].set_ylabel("Position (m)")
    axes[0].legend(loc="best", ncol=3)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, np.rad2deg(aux[:, 0]), "c--", linewidth=1.5, label="phi_cmd")
    axes[1].plot(t, np.rad2deg(state[:, 0]), "c", linewidth=2, label="phi")
    axes[1].plot(t, np.rad2deg(aux[:, 1]), "y--", linewidth=1.5, label="theta_cmd")
    axes[1].plot(t, np.rad2deg(state[:, 2]), "y", linewidth=2, label="theta")
    axes[1].plot(t, np.rad2deg(desired[:, 4]), "k--", linewidth=1.5, label="psi_d")
    axes[1].plot(t, np.rad2deg(state[:, 4]), "k", linewidth=2, label="psi")
    axes[1].set_ylabel("Angle (deg)")
    axes[1].legend(loc="best", ncol=3)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, control[:, 0], linewidth=2, label="u1 thrust")
    axes[2].plot(t, control[:, 1], linewidth=2, label="u2 roll")
    axes[2].plot(t, control[:, 2], linewidth=2, label="u3 pitch")
    axes[2].plot(t, control[:, 3], linewidth=2, label="u4 yaw")
    axes[2].set_ylabel("Control")
    axes[2].legend(loc="best", ncol=4)
    axes[2].grid(True, alpha=0.3)

    pos_error_norm = np.linalg.norm(desired[:, [6, 8, 10]] - state[:, [6, 8, 10]], axis=1)
    att_error_norm = np.rad2deg(np.linalg.norm(desired[:, [0, 2, 4]] - state[:, [0, 2, 4]], axis=1))
    axes[3].plot(t, pos_error_norm, "b", linewidth=2, label="||position error||")
    axes[3].plot(t, att_error_norm, "r", linewidth=2, label="||attitude error|| (deg)")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel("Error norm")
    axes[3].legend(loc="best")
    axes[3].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(overview_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(overview_path)

    saved_paths.append(_save_altitude_figure(t, state, desired, control, out_dir / "altitude.png"))
    saved_paths.append(_save_attitude_figure(t, state, desired, aux, out_dir / "attitude.png"))
    saved_paths.append(_save_position_figure(t, state, desired, out_dir / "position_xy.png"))
    saved_paths.append(_save_control_figure(t, control, out_dir / "control_inputs.png"))
    return saved_paths


def _save_altitude_figure(
    t: np.ndarray,
    state: np.ndarray,
    desired: np.ndarray,
    control: np.ndarray,
    output_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.suptitle("Altitude Channel", fontsize=14)

    axes[0].plot(t, desired[:, 6], "g--", linewidth=2, label="z_d")
    axes[0].plot(t, state[:, 6], "b", linewidth=2.5, label="z")
    axes[0].set_ylabel("Altitude (m)")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, control[:, 0], "b", linewidth=2, label="u1 thrust")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Thrust")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _save_attitude_figure(
    t: np.ndarray,
    state: np.ndarray,
    desired: np.ndarray,
    aux: np.ndarray,
    output_path: Path,
) -> Path:
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    fig.suptitle("Attitude Channels", fontsize=14)

    axes[0].plot(t, np.rad2deg(aux[:, 0]), "g--", linewidth=2, label="phi_cmd")
    axes[0].plot(t, np.rad2deg(state[:, 0]), "b", linewidth=2.5, label="phi")
    axes[0].set_ylabel("Roll (deg)")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, np.rad2deg(aux[:, 1]), "g--", linewidth=2, label="theta_cmd")
    axes[1].plot(t, np.rad2deg(state[:, 2]), "b", linewidth=2.5, label="theta")
    axes[1].set_ylabel("Pitch (deg)")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, np.rad2deg(desired[:, 4]), "g--", linewidth=2, label="psi_d")
    axes[2].plot(t, np.rad2deg(state[:, 4]), "b", linewidth=2.5, label="psi")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Yaw (deg)")
    axes[2].legend(loc="best")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _save_position_figure(
    t: np.ndarray,
    state: np.ndarray,
    desired: np.ndarray,
    output_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.suptitle("Planar Position Channels", fontsize=14)

    axes[0].plot(t, desired[:, 8], "g--", linewidth=2, label="x_d")
    axes[0].plot(t, state[:, 8], "b", linewidth=2.5, label="x")
    axes[0].set_ylabel("X Position (m)")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, desired[:, 10], "g--", linewidth=2, label="y_d")
    axes[1].plot(t, state[:, 10], "b", linewidth=2.5, label="y")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Y Position (m)")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _save_control_figure(
    t: np.ndarray,
    control: np.ndarray,
    output_path: Path,
) -> Path:
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    fig.suptitle("Control Inputs", fontsize=14)
    labels = ["u1 thrust", "u2 roll torque", "u3 pitch torque", "u4 yaw torque"]

    for idx, ax in enumerate(axes):
        ax.plot(t, control[:, idx], linewidth=2.2, label=labels[idx])
        ax.set_ylabel(labels[idx])
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (s)")

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    main()
