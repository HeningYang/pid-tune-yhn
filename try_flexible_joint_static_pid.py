import numpy as np
import matplotlib.pyplot as plt

from flexible_joint_env.dynamics import FlexibleJointDynamicsConfig, FlexibleJointPlant
from flexible_joint_env.controller import PIDController, PIDConfig, PIDGains



def desired_theta(t: float) -> float:
    # 镇定任务：目标始终为原点平衡位置 theta_ref = 0
    return 0.0


# Helper: Khalil normal-form coordinates and sliding variable
def compute_normal_form_and_sigma(state_hist, dyn_cfg):
    """Compute Khalil normal-form coordinates and sliding variable used in the paper.

    z = [theta1, theta1_dot, theta2, theta2_dot]
    x1 = z1
    x2 = z2
    x3 = -a sin(z1) - b(z1 - z3)
    x4 = -a z2 cos(z1) - b(z2 - z4)
    sigma = M [x1, x2, x3]^T + x4
    """
    z1 = state_hist[:, 0]
    z2 = state_hist[:, 1]
    z3 = state_hist[:, 2]
    z4 = state_hist[:, 3]

    a = dyn_cfg.m0gl / dyn_cfg.I
    b = dyn_cfg.k / dyn_cfg.I

    x1 = z1
    x2 = z2
    x3 = -a * np.sin(z1) - b * (z1 - z3)
    x4 = -a * z2 * np.cos(z1) - b * (z2 - z4)

    M = np.array([64.48, 48.24, 12.03], dtype=np.float64)
    sigma = M[0] * x1 + M[1] * x2 + M[2] * x3 + x4

    x_hist = np.column_stack([x1, x2, x3, x4])
    return x_hist, sigma


def compute_metrics(t, theta_ref, theta1, theta2, error, control):
    dt = t[1] - t[0]

    mse = np.mean(error ** 2)
    iae = np.sum(np.abs(error)) * dt
    terminal_error = error[-1]
    max_abs_u = np.max(np.abs(control))
    max_flex_deflection = np.max(np.abs(theta1 - theta2))

    overshoot = max(np.max(theta1 - theta_ref), 0.0)

    return {
        "MSE": mse,
        "IAE": iae,
        "Terminal error": terminal_error,
        "Overshoot": overshoot,
        "Max |u|": max_abs_u,
        "Max |theta1-theta2|": max_flex_deflection,
    }


def run_simulation():
    dt = 0.001
    # The paper's flexible-joint manipulator example uses a 5 s stabilization simulation.
    horizon = 5.0
    steps = int(horizon / dt)

    # 仿照论文中的 flexible-joint manipulator 控制案例：
    # 使用标称柔性关节模型，从非零初始状态镇定到原点。
    # 这里仍使用 PID 作为 baseline 控制器；论文原文使用 event-triggered sliding mode control。
    dyn_cfg = FlexibleJointDynamicsConfig(
        dt=dt,
        disturbance_type="none",
        disturbance_amplitude=0.0,
        process_noise_std=0.0,
    )

    plant = FlexibleJointPlant(dyn_cfg)
    # 初始偏移状态：[连杆角 theta1, 连杆角速度, 电机角 theta2, 电机角速度]
    # 目标是让 theta1 和 theta2 都回到 0 附近。
    initial_state = np.array([0.3, 0.0, 0.0, 0.0])
    plant.reset(state=initial_state)

    pid = PIDController(PIDConfig(
        dt=dt,
        u_min=-2.0,
        u_max=2.0,
        integral_limit=2.0,
    ))

    # Low-oscillation PID baseline for the flexible-joint stabilization task.
    gains = PIDGains(
        kp=0.15,
        ki=0.0,
        kd=0.007,
    )

    t_hist = np.zeros(steps)
    ref_hist = np.zeros(steps)
    state_hist = np.zeros((steps, 4))
    u_hist = np.zeros(steps)
    error_hist = np.zeros(steps)

    for k in range(steps):
        t = k * dt
        state = plant.output()

        theta1 = state[0]
        ref = desired_theta(t)
        error = ref - theta1

        u = pid.step(error, gains)
        next_state = plant.step(u)

        t_hist[k] = t
        ref_hist[k] = ref
        state_hist[k] = next_state
        u_hist[k] = u
        error_hist[k] = error

    theta1 = state_hist[:, 0]
    theta1_dot = state_hist[:, 1]
    theta2 = state_hist[:, 2]
    theta2_dot = state_hist[:, 3]

    x_hist, sigma_hist = compute_normal_form_and_sigma(state_hist, dyn_cfg)

    metrics = compute_metrics(
        t_hist,
        ref_hist,
        theta1,
        theta2,
        error_hist,
        u_hist,
    )
    metrics["Max |sigma|"] = float(np.max(np.abs(sigma_hist)))
    metrics["Terminal sigma"] = float(sigma_hist[-1])

    print("=== Flexible Joint PID Simulation ===")
    print(f"PID gains: Kp={gains.kp}, Ki={gains.ki}, Kd={gains.kd}")
    for k, v in metrics.items():
        print(f"{k}: {v:.6f}")

    plt.figure(figsize=(12, 11))

    plt.subplot(5, 1, 1)
    plt.plot(t_hist, theta1, label="z1 = theta1 link")
    plt.plot(t_hist, theta1_dot, label="z2 = theta1_dot")
    plt.plot(t_hist, theta2, label="z3 = theta2 motor")
    plt.plot(t_hist, theta2_dot, label="z4 = theta2_dot")
    plt.ylabel("states")
    plt.legend(loc="upper right")
    plt.grid(True)

    plt.subplot(5, 1, 2)
    plt.plot(t_hist, ref_hist, "--", label="theta_ref = 0")
    plt.plot(t_hist, theta1, label="theta1 link")
    plt.plot(t_hist, theta2, label="theta2 motor")
    plt.ylabel("angle (rad)")
    plt.legend(loc="upper right")
    plt.grid(True)

    plt.subplot(5, 1, 3)
    plt.plot(t_hist, theta1 - theta2, label="elastic deflection theta1-theta2")
    plt.ylabel("deflection")
    plt.legend(loc="upper right")
    plt.grid(True)

    plt.subplot(5, 1, 4)
    plt.plot(t_hist, sigma_hist, label="sigma(x)")
    plt.axhline(1.0, linestyle="--", linewidth=1.0, label="+nu (paper: nu=1)")
    plt.axhline(-1.0, linestyle="--", linewidth=1.0, label="-nu (paper: nu=1)")
    plt.ylabel("sigma")
    plt.legend(loc="upper right")
    plt.grid(True)

    plt.subplot(5, 1, 5)
    plt.plot(t_hist, u_hist, label="control torque u")
    plt.plot(t_hist, error_hist, label="tracking error")
    plt.xlabel("time (s)")
    plt.ylabel("u / error")
    plt.legend(loc="upper right")
    plt.grid(True)

    plt.suptitle("Flexible-Joint Manipulator Stabilization with Low-Oscillation PID")
    plt.tight_layout()
    plt.savefig("flexible_joint_low_oscillation_pid.png", dpi=300)
    print("Saved figure to flexible_joint_low_oscillation_pid.png")
    plt.show()


if __name__ == "__main__":
    run_simulation()
