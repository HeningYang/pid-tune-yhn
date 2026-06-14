import numpy as np
import matplotlib.pyplot as plt

from srail_env.plant import SecondOrderDelayPlant, SecondOrderDelayPlantConfig
from srail_env.pid import PIDController, PIDConfig


def run_closed_loop(delay_seconds: float, gains: tuple[float, float, float], n: int = 1200, dt: float = 0.1, setpoint: float = 7.5):
    plant = SecondOrderDelayPlant(
        SecondOrderDelayPlantConfig(
            dt=dt,
            delay_seconds=delay_seconds,
            numerator=0.3,
            a2=25.0,
            a1=10.0,
            a0=1.0,
            y0=0.0,
            ydot0=0.0,
        )
    )

    pid = PIDController(
        PIDConfig(
            dt=dt,
            u_min=None,
            u_max=None,
            i_min=None,
            i_max=None,
            derivative_on_measurement=True,
        )
    )

    kp, ki, kd = gains

    t = np.arange(n) * dt
    r = np.full(n, setpoint, dtype=float)
    u = np.zeros(n, dtype=float)
    y = np.zeros(n, dtype=float)
    e = np.zeros(n, dtype=float)

    plant.reset(y0=0.0, ydot0=0.0, u0=0.0)
    pid.reset()

    current_y = plant.y

    for k in range(n):
        current_error = setpoint - current_y
        current_u = pid.step(current_error, gains=gains, output=current_y)
        current_y = plant.step(current_u)

        e[k] = current_error
        u[k] = current_u
        y[k] = current_y

    mae = np.mean(np.abs(e))
    mse = np.mean(e ** 2)
    ise = np.sum(e ** 2)
    iae = np.sum(np.abs(e))
    overshoot = max(0.0, np.max(y) - setpoint)
    terminal_error = setpoint - y[-1]

    metrics = {
        "MAE": mae,
        "MSE": mse,
        "ISE": ise,
        "IAE": iae,
        "Overshoot": overshoot,
        "Terminal error": terminal_error,
    }

    traj = {"t": t, "r": r, "u": u, "y": y, "e": e}
    return traj, metrics


# 固定同一组 PID 参数
gains = (3.0, 0.15, 0.8)
kp, ki, kd = gains

# 跑两组：无延迟 vs 10秒延迟
traj_d0, metrics_d0 = run_closed_loop(delay_seconds=0.0, gains=gains)
traj_d10, metrics_d10 = run_closed_loop(delay_seconds=10.0, gains=gains)

print(f"PID gains = Kp={kp}, Ki={ki}, Kd={kd}\n")

print("=== delay = 0 ===")
for k, v in metrics_d0.items():
    print(f"{k} = {v}")

print("\n=== delay = 10 ===")
for k, v in metrics_d10.items():
    print(f"{k} = {v}")

# 画对比图
plt.figure(figsize=(12, 9))

plt.subplot(3, 1, 1)
plt.plot(traj_d0["t"], traj_d0["r"], "k--", label="setpoint")
plt.plot(traj_d0["t"], traj_d0["y"], label="output y (delay=0)")
plt.plot(traj_d10["t"], traj_d10["y"], label="output y (delay=10)")
plt.legend()
plt.grid(True)
plt.title(f"Same PID under different delays: Kp={kp}, Ki={ki}, Kd={kd}")

plt.subplot(3, 1, 2)
plt.plot(traj_d0["t"], traj_d0["u"], label="control u (delay=0)")
plt.plot(traj_d10["t"], traj_d10["u"], label="control u (delay=10)")
plt.legend()
plt.grid(True)

plt.subplot(3, 1, 3)
plt.plot(traj_d0["t"], traj_d0["e"], label="error e (delay=0)")
plt.plot(traj_d10["t"], traj_d10["e"], label="error e (delay=10)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()