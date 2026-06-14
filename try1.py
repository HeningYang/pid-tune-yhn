import numpy as np
import matplotlib.pyplot as plt

from srail_env.plant import SecondOrderDelayPlant, SecondOrderDelayPlantConfig
from srail_env.pid import PIDController, PIDConfig

# 1. 建 plant
plant = SecondOrderDelayPlant(
    SecondOrderDelayPlantConfig(
        dt=0.1,
        delay_seconds=10.0,
        numerator=0.3,
        a2=25.0,
        a1=10.0,
        a0=1.0,
        y0=0.0,
        ydot0=0.0,
    )
)

# 2. 建 PID
pid = PIDController(
    PIDConfig(
        dt=0.1,
        u_min=None,
        u_max=None,
        i_min=None,
        i_max=None,
        derivative_on_measurement=True,
    )
)


# 3. 固定 PID 参数
#kp, ki, kd = 2.0, 0.1, 0.5
kp, ki, kd = 3.0, 0.15, 0.8
gains = (kp, ki, kd)

# 4. 仿真设置
n = 1200
dt = 0.1
setpoint = 7.5

t = np.arange(n) * dt
r = np.full(n, setpoint, dtype=float)
u = np.zeros(n, dtype=float)
y = np.zeros(n, dtype=float)
e = np.zeros(n, dtype=float)

# 5. reset
plant.reset(y0=0.0, ydot0=0.0, u0=0.0)
pid.reset()

current_y = plant.y

# 6. 闭环循环
for k in range(n):
    current_error = setpoint - current_y
    current_u = pid.step(current_error, gains=gains, output=current_y)
    current_y = plant.step(current_u)

    e[k] = current_error
    u[k] = current_u
    y[k] = current_y

# 7. 指标
mae = np.mean(np.abs(e))
mse = np.mean(e ** 2)
ise = np.sum(e ** 2)
iae = np.sum(np.abs(e))
overshoot = max(0.0, np.max(y) - setpoint)
terminal_error = setpoint - y[-1]

print("MAE =", mae)
print("MSE =", mse)
print("ISE =", ise)
print("IAE =", iae)
print("Overshoot =", overshoot)
print("Terminal error =", terminal_error)

# 8. 画图
plt.figure(figsize=(10, 8))

plt.subplot(3, 1, 1)
plt.plot(t, r, label="setpoint")
plt.plot(t, y, label="output y")
plt.legend()
plt.grid(True)
plt.title(f"PID response: Kp={kp}, Ki={ki}, Kd={kd}")

plt.subplot(3, 1, 2)
plt.plot(t, u, label="control u")
plt.legend()
plt.grid(True)

plt.subplot(3, 1, 3)
plt.plot(t, e, label="error e")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()