from __future__ import annotations

import argparse
import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from srail_env.plant import SecondOrderDelayPlant, SecondOrderDelayPlantConfig


@dataclass
class OnlineSensitivityConfig:
    dt: float = 0.1
    numerator: float = 0.3
    a2: float = 25.0
    a1: float = 10.0
    a0: float = 1.0
    delay_seconds: float = 3.0
    setpoint: float = 7.5
    setpoint_after: float | None = None
    setpoint_switch_fraction: float = 0.5
    disturbance_std: float = 0.0
    seed: int = 0

    n_steps: int = 1200
    history_window: int = 60
    prediction_horizon: int | None = None

    init_kp: float = 6.6361589431762695
    init_ki: float = 0.5278228521347046
    init_kd: float = 0.05
    baseline_kp: float = 4.0
    baseline_ki: float = 0.8
    baseline_kd: float = 1.2

    kp_min: float = 0.0
    kp_max: float = 15.0
    ki_min: float = 0.0
    ki_max: float = 15.0
    kd_min: float = 0.0
    kd_max: float = 10.0
    u_min: float = -50.0
    u_max: float = 50.0
    load_disturbance: float = 0.0
    load_disturbance_fraction: float = 0.65
    plant_gain_scale: float = 1.0
    plant_gain_scale_after: float | None = None
    plant_change_fraction: float = 0.5
    i_min: float = -80.0
    i_max: float = 80.0
    derivative_on_measurement: bool = True

    predictor_hidden: int = 64
    predictor_lr: float = 1e-3
    sigma_domain: float = 0.10
    replay_capacity: int = 2048
    batch_size: int = 64
    train_start_samples: int = 1
    predictor_updates_per_step: int = 1
    online_update_start: int = 0

    eta_kp: float = 3.0e-1
    eta_ki: float = 1.2e-2
    eta_kd: float = 6.0e-2
    max_step_kp: float = 0.02
    max_step_ki: float = 0.002
    max_step_kd: float = 0.005
    sensitivity_clip: float = 2.0
    sigma_confidence_scale: float = 0.35
    max_sigma_for_update: float = 1.0
    min_update_confidence: float = 0.10
    update_regularization: float = 0.2
    max_prediction_error_for_update: float = 12.0
    saturation_guard: float = 0.98

    out_dir: str = "artifacts/online_sensitivity_pid"


@dataclass
class PIDMemory:
    integral: float = 0.0
    prev_error: float = 0.0
    prev_y: float = 0.0
    has_prev: bool = False


class MuSigmaValueHorizonPredictor(nn.Module):
    """
    Online predictor with A2C-style heads.

        history/state -> shared encoder -> mu / sigma / value

    The network does not generate PID gains or gain increments. It predicts the future output
    mean, uncertainty, and a value-like prediction-quality score used by the online tuner.
    """

    def __init__(self, input_dim: int, hidden_dim: int, sigma_domain: float):
        super().__init__()
        self.sigma_domain = float(sigma_domain)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=True),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
            nn.Tanh(),
        )
        self.mu = nn.Linear(hidden_dim, 1)
        self.sig = nn.Linear(hidden_dim, 1)
        self.v = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.mu(h)
        sigma = self.sigma_domain * (1.0 + torch.tanh(self.sig(h))) + 1e-6
        value = self.v(h)
        return mu, sigma, value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run an online PID tuning experiment where a neural predictor supplies "
            "local output sensitivity instead of directly outputting PID gains."
        )
    )
    parser.add_argument("--out-dir", type=str, default=OnlineSensitivityConfig.out_dir)
    parser.add_argument("--n-steps", type=int, default=OnlineSensitivityConfig.n_steps)
    parser.add_argument("--seed", type=int, default=OnlineSensitivityConfig.seed)
    parser.add_argument("--dt", type=float, default=OnlineSensitivityConfig.dt)
    parser.add_argument("--numerator", type=float, default=OnlineSensitivityConfig.numerator)
    parser.add_argument("--a2", type=float, default=OnlineSensitivityConfig.a2)
    parser.add_argument("--a1", type=float, default=OnlineSensitivityConfig.a1)
    parser.add_argument("--a0", type=float, default=OnlineSensitivityConfig.a0)
    parser.add_argument("--delay-seconds", type=float, default=OnlineSensitivityConfig.delay_seconds)
    parser.add_argument("--setpoint", type=float, default=OnlineSensitivityConfig.setpoint)
    parser.add_argument("--setpoint-after", type=float, default=None)
    parser.add_argument("--setpoint-switch-fraction", type=float, default=OnlineSensitivityConfig.setpoint_switch_fraction)
    parser.add_argument("--disturbance-std", type=float, default=OnlineSensitivityConfig.disturbance_std)
    parser.add_argument("--load-disturbance", type=float, default=OnlineSensitivityConfig.load_disturbance)
    parser.add_argument("--load-disturbance-fraction", type=float, default=OnlineSensitivityConfig.load_disturbance_fraction)
    parser.add_argument("--plant-gain-scale", type=float, default=OnlineSensitivityConfig.plant_gain_scale)
    parser.add_argument("--plant-gain-scale-after", type=float, default=None)
    parser.add_argument("--plant-change-fraction", type=float, default=OnlineSensitivityConfig.plant_change_fraction)
    parser.add_argument("--prediction-horizon", type=int, default=None)
    parser.add_argument("--history-window", type=int, default=OnlineSensitivityConfig.history_window)
    parser.add_argument("--init-kp", type=float, default=OnlineSensitivityConfig.init_kp)
    parser.add_argument("--init-ki", type=float, default=OnlineSensitivityConfig.init_ki)
    parser.add_argument("--init-kd", type=float, default=OnlineSensitivityConfig.init_kd)
    parser.add_argument("--eta-kp", type=float, default=OnlineSensitivityConfig.eta_kp)
    parser.add_argument("--eta-ki", type=float, default=OnlineSensitivityConfig.eta_ki)
    parser.add_argument("--eta-kd", type=float, default=OnlineSensitivityConfig.eta_kd)
    parser.add_argument("--sigma-domain", type=float, default=OnlineSensitivityConfig.sigma_domain)
    parser.add_argument("--sigma-confidence-scale", type=float, default=OnlineSensitivityConfig.sigma_confidence_scale)
    parser.add_argument("--max-sigma-for-update", type=float, default=OnlineSensitivityConfig.max_sigma_for_update)
    parser.add_argument("--min-update-confidence", type=float, default=OnlineSensitivityConfig.min_update_confidence)
    parser.add_argument("--update-regularization", type=float, default=OnlineSensitivityConfig.update_regularization)
    parser.add_argument("--train-start-samples", type=int, default=OnlineSensitivityConfig.train_start_samples)
    parser.add_argument("--online-update-start", type=int, default=OnlineSensitivityConfig.online_update_start)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> OnlineSensitivityConfig:
    return OnlineSensitivityConfig(
        dt=float(args.dt),
        numerator=float(args.numerator),
        a2=float(args.a2),
        a1=float(args.a1),
        a0=float(args.a0),
        delay_seconds=float(args.delay_seconds),
        setpoint=float(args.setpoint),
        setpoint_after=None if args.setpoint_after is None else float(args.setpoint_after),
        setpoint_switch_fraction=float(args.setpoint_switch_fraction),
        disturbance_std=float(args.disturbance_std),
        load_disturbance=float(args.load_disturbance),
        load_disturbance_fraction=float(args.load_disturbance_fraction),
        plant_gain_scale=float(args.plant_gain_scale),
        plant_gain_scale_after=None if args.plant_gain_scale_after is None else float(args.plant_gain_scale_after),
        plant_change_fraction=float(args.plant_change_fraction),
        seed=int(args.seed),
        n_steps=int(args.n_steps),
        history_window=int(args.history_window),
        prediction_horizon=None if args.prediction_horizon is None else int(args.prediction_horizon),
        init_kp=float(args.init_kp),
        init_ki=float(args.init_ki),
        init_kd=float(args.init_kd),
        eta_kp=float(args.eta_kp),
        eta_ki=float(args.eta_ki),
        eta_kd=float(args.eta_kd),
        sigma_domain=float(args.sigma_domain),
        sigma_confidence_scale=float(args.sigma_confidence_scale),
        max_sigma_for_update=float(args.max_sigma_for_update),
        min_update_confidence=float(args.min_update_confidence),
        update_regularization=float(args.update_regularization),
        train_start_samples=int(args.train_start_samples),
        online_update_start=int(args.online_update_start),
        out_dir=str(args.out_dir),
    )


def build_plant_config(config: OnlineSensitivityConfig) -> SecondOrderDelayPlantConfig:
    return SecondOrderDelayPlantConfig(
        dt=float(config.dt),
        delay_seconds=float(config.delay_seconds),
        numerator=float(config.numerator) * float(config.plant_gain_scale),
        a2=float(config.a2),
        a1=float(config.a1),
        a0=float(config.a0),
        y0=0.0,
        ydot0=0.0,
    )


def infer_prediction_horizon(config: OnlineSensitivityConfig) -> int:
    if config.prediction_horizon is not None:
        return int(config.prediction_horizon)
    delay_steps = int(round(config.delay_seconds / config.dt))
    return max(1, delay_steps + 5)


def gain_bounds(config: OnlineSensitivityConfig) -> tuple[np.ndarray, np.ndarray]:
    lower = np.asarray([config.kp_min, config.ki_min, config.kd_min], dtype=np.float32)
    upper = np.asarray([config.kp_max, config.ki_max, config.kd_max], dtype=np.float32)
    return lower, upper


def make_feature(
    *,
    y_history: deque[float],
    u_history: deque[float],
    setpoint: float,
    error: float,
    integral: float,
    derivative_basis: float,
    gains: np.ndarray,
    config: OnlineSensitivityConfig,
) -> np.ndarray:
    y_scale = output_scale(config)
    u_scale = control_scale(config)
    integral_scale = y_scale * max(10.0, 2.0 * config.delay_seconds)
    derivative_scale = y_scale / max(config.dt, 1e-6)
    _, upper = gain_bounds(config)
    gain_scale = np.maximum(upper, 1.0)

    y_part = np.asarray(y_history, dtype=np.float32) / y_scale
    u_part = np.asarray(u_history, dtype=np.float32) / u_scale
    extra = np.asarray(
        [
            float(setpoint) / y_scale,
            float(error) / y_scale,
            float(integral) / integral_scale,
            float(derivative_basis) / derivative_scale,
            float(gains[0]) / gain_scale[0],
            float(gains[1]) / gain_scale[1],
            float(gains[2]) / gain_scale[2],
        ],
        dtype=np.float32,
    )
    return np.concatenate([y_part, u_part, extra]).astype(np.float32)


def current_u_feature_index(config: OnlineSensitivityConfig) -> int:
    return 2 * int(config.history_window) - 1


def output_scale(config: OnlineSensitivityConfig) -> float:
    values = [abs(float(config.setpoint)), 1.0]
    if config.setpoint_after is not None:
        values.append(abs(float(config.setpoint_after)))
    return max(values)


def control_scale(config: OnlineSensitivityConfig) -> float:
    return max(abs(float(config.u_min)), abs(float(config.u_max)), 1.0)


def build_setpoint_profile(config: OnlineSensitivityConfig, n_steps: int) -> np.ndarray:
    r = np.full(int(n_steps), float(config.setpoint), dtype=np.float32)
    if config.setpoint_after is None:
        return r
    switch_step = fraction_to_step(config.setpoint_switch_fraction, n_steps)
    r[switch_step:] = float(config.setpoint_after)
    return r


def build_load_disturbance_profile(config: OnlineSensitivityConfig, n_steps: int) -> np.ndarray:
    d = np.zeros(int(n_steps), dtype=np.float32)
    if abs(float(config.load_disturbance)) <= 0.0:
        return d
    start_step = fraction_to_step(config.load_disturbance_fraction, n_steps)
    d[start_step:] = float(config.load_disturbance)
    return d


def fraction_to_step(fraction: float, n_steps: int) -> int:
    return int(np.clip(round(float(fraction) * int(n_steps)), 0, int(n_steps)))


def plant_change_step(config: OnlineSensitivityConfig, n_steps: int) -> int | None:
    if config.plant_gain_scale_after is None:
        return None
    return fraction_to_step(config.plant_change_fraction, n_steps)


def apply_plant_gain_scale(plant: SecondOrderDelayPlant, *, nominal_numerator: float, scale: float) -> None:
    plant.config.numerator = float(nominal_numerator) * float(scale)
    plant.B = np.array([0.0, plant.config.numerator / plant.config.a2], dtype=float)


def pid_step(
    *,
    y: float,
    setpoint: float,
    gains: np.ndarray,
    memory: PIDMemory,
    config: OnlineSensitivityConfig,
) -> tuple[float, float, float, float, float]:
    kp, ki, kd = (float(gains[0]), float(gains[1]), float(gains[2]))
    error = float(setpoint) - float(y)
    memory.integral += error * float(config.dt)
    memory.integral = float(np.clip(memory.integral, config.i_min, config.i_max))

    if memory.has_prev:
        d_error = (error - memory.prev_error) / float(config.dt)
        d_y = (float(y) - memory.prev_y) / float(config.dt)
    else:
        d_error = 0.0
        d_y = 0.0
        memory.has_prev = True

    derivative_basis = -d_y if config.derivative_on_measurement else d_error
    u_raw = kp * error + ki * memory.integral + kd * derivative_basis
    u = float(np.clip(u_raw, config.u_min, config.u_max))

    memory.prev_error = error
    memory.prev_y = float(y)
    return u, float(u_raw), error, float(memory.integral), float(derivative_basis)


def rollout_fixed_pid(config: OnlineSensitivityConfig, gains: np.ndarray) -> dict:
    rng = np.random.default_rng(int(config.seed) + 1000)
    plant = SecondOrderDelayPlant(build_plant_config(config))
    current_y = plant.reset(y0=0.0, ydot0=0.0, u0=0.0)
    memory = PIDMemory(prev_y=float(current_y))

    n_steps = int(config.n_steps)
    t = np.arange(n_steps, dtype=np.float32) * float(config.dt)
    r = build_setpoint_profile(config, n_steps)
    load_disturbance = build_load_disturbance_profile(config, n_steps)
    change_step = plant_change_step(config, n_steps)
    y = np.zeros(n_steps, dtype=np.float32)
    u = np.zeros(n_steps, dtype=np.float32)
    e = np.zeros(n_steps, dtype=np.float32)

    for k in range(n_steps):
        if change_step is not None and k == change_step:
            apply_plant_gain_scale(plant, nominal_numerator=config.numerator, scale=float(config.plant_gain_scale_after))
        current_setpoint = float(r[k])
        measurement = float(current_y + rng.normal(0.0, config.disturbance_std))
        current_u, _, _, _, _ = pid_step(y=measurement, setpoint=current_setpoint, gains=gains, memory=memory, config=config)
        current_y = plant.step(float(current_u + load_disturbance[k]))
        y[k] = float(current_y)
        u[k] = float(current_u)
        e[k] = float(current_setpoint - current_y)

    rollout = finalize_rollout(t=t, r=r, y=y, u=u, e=e, gains=gains)
    rollout["load_disturbance"] = load_disturbance
    return rollout


def train_predictor(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    replay: deque[tuple[np.ndarray, float]],
    config: OnlineSensitivityConfig,
    rng: np.random.Generator,
) -> float:
    if len(replay) < int(config.train_start_samples):
        return float("nan")

    losses: list[float] = []
    replay_len = len(replay)
    for _ in range(int(config.predictor_updates_per_step)):
        current_batch_size = min(int(config.batch_size), replay_len)
        batch_indices = rng.choice(replay_len, size=current_batch_size, replace=False)
        features = np.stack([replay[int(i)][0] for i in batch_indices]).astype(np.float32)
        targets = np.asarray([replay[int(i)][1] for i in batch_indices], dtype=np.float32).reshape(-1, 1)

        x = torch.from_numpy(features)
        y_target = torch.from_numpy(targets)
        mu, sigma, value = model(x)
        prediction_error = mu - y_target
        prediction_loss = torch.mean(prediction_error**2)
        sigma_target = torch.abs(prediction_error.detach())
        sigma_loss = torch.mean((sigma - sigma_target) ** 2)
        value_target = -(prediction_error.detach() ** 2)
        value_loss = torch.mean((value - value_target) ** 2)
        loss = prediction_loss + 0.1 * sigma_loss + 0.1 * value_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))

    return float(np.mean(losses))


def predictor_sensitivity_update(
    *,
    model: nn.Module,
    feature: np.ndarray,
    gains: np.ndarray,
    pid_basis: np.ndarray,
    setpoint: float,
    u_raw: float,
    config: OnlineSensitivityConfig,
) -> tuple[np.ndarray, dict]:
    model.eval()
    x = torch.tensor(feature.reshape(1, -1), dtype=torch.float32, requires_grad=True)
    mu_norm, sigma_norm, value = model(x)
    y_hat_norm = mu_norm[0, 0]
    grad = torch.autograd.grad(y_hat_norm, x, retain_graph=False, create_graph=False)[0]
    grad_u_norm = float(grad[0, current_u_feature_index(config)].detach().cpu().item())

    y_hat = float(y_hat_norm.detach().cpu().item()) * output_scale(config)
    sigma = float(sigma_norm[0, 0].detach().cpu().item()) * output_scale(config)
    critic_value = float(value[0, 0].detach().cpu().item())
    sensitivity = grad_u_norm * output_scale(config) / control_scale(config)
    sensitivity = float(np.clip(sensitivity, -config.sensitivity_clip, config.sensitivity_clip))
    pred_error = float(setpoint - y_hat)

    lower, upper = gain_bounds(config)
    eta = np.asarray([config.eta_kp, config.eta_ki, config.eta_kd], dtype=np.float32)
    max_step = np.asarray([config.max_step_kp, config.max_step_ki, config.max_step_kd], dtype=np.float32)
    sigma_scale = max(float(config.sigma_confidence_scale), 1e-6)
    sigma_for_gate = max(float(sigma), 0.0)
    update_confidence = 1.0 / (1.0 + (sigma_for_gate / sigma_scale) ** 2)
    phi = pid_basis.astype(np.float32)
    update_normalizer = float(config.update_regularization) + float((sensitivity**2) * np.dot(phi, phi))
    update_normalizer = max(update_normalizer, 1e-6)
    raw_delta = update_confidence * eta * pred_error * sensitivity * phi / update_normalizer
    delta = np.clip(raw_delta, -max_step, max_step).astype(np.float32)

    saturated = abs(float(u_raw)) >= config.saturation_guard * max(abs(config.u_min), abs(config.u_max))
    finite = np.all(np.isfinite(delta)) and np.isfinite(y_hat) and np.isfinite(sensitivity)
    prediction_ok = abs(pred_error) <= float(config.max_prediction_error_for_update)
    sigma_ok = sigma_for_gate <= float(config.max_sigma_for_update)
    confidence_ok = update_confidence >= float(config.min_update_confidence)
    applied = bool((not saturated) and finite and prediction_ok and sigma_ok and confidence_ok)

    new_gains = gains.copy()
    if applied:
        new_gains = np.clip(gains + delta, lower, upper).astype(np.float32)

    info = {
        "applied": applied,
        "y_hat": y_hat,
        "sigma": sigma,
        "value": critic_value,
        "pred_error": pred_error,
        "sensitivity": sensitivity,
        "update_confidence": float(update_confidence),
        "update_normalizer": float(update_normalizer),
        "delta_kp": float(delta[0]),
        "delta_ki": float(delta[1]),
        "delta_kd": float(delta[2]),
        "saturated": bool(saturated),
        "prediction_ok": bool(prediction_ok),
        "sigma_ok": bool(sigma_ok),
        "confidence_ok": bool(confidence_ok),
    }
    model.train()
    return new_gains, info


def run_online_sensitivity_pid(config: OnlineSensitivityConfig) -> tuple[dict, nn.Module]:
    torch.manual_seed(int(config.seed))
    rng = np.random.default_rng(int(config.seed))
    plant = SecondOrderDelayPlant(build_plant_config(config))
    current_y = plant.reset(y0=0.0, ydot0=0.0, u0=0.0)
    memory = PIDMemory(prev_y=float(current_y))

    horizon = infer_prediction_horizon(config)
    if config.history_window < horizon:
        raise ValueError("history_window should be at least as large as prediction_horizon for this delayed plant.")

    input_dim = int(config.history_window) * 2 + 7
    model = MuSigmaValueHorizonPredictor(
        input_dim=input_dim,
        hidden_dim=int(config.predictor_hidden),
        sigma_domain=float(config.sigma_domain),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.predictor_lr))

    y_history = deque([float(current_y)] * int(config.history_window), maxlen=int(config.history_window))
    u_history = deque([0.0] * int(config.history_window), maxlen=int(config.history_window))
    pending = deque()
    replay: deque[tuple[np.ndarray, float]] = deque(maxlen=int(config.replay_capacity))

    n_steps = int(config.n_steps)
    t = np.arange(n_steps, dtype=np.float32) * float(config.dt)
    r = build_setpoint_profile(config, n_steps)
    load_disturbance = build_load_disturbance_profile(config, n_steps)
    change_step = plant_change_step(config, n_steps)
    y = np.zeros(n_steps, dtype=np.float32)
    u = np.zeros(n_steps, dtype=np.float32)
    e = np.zeros(n_steps, dtype=np.float32)
    kp = np.zeros(n_steps, dtype=np.float32)
    ki = np.zeros(n_steps, dtype=np.float32)
    kd = np.zeros(n_steps, dtype=np.float32)
    y_hat = np.full(n_steps, np.nan, dtype=np.float32)
    sigma_hat = np.full(n_steps, np.nan, dtype=np.float32)
    critic_value = np.full(n_steps, np.nan, dtype=np.float32)
    sensitivity = np.full(n_steps, np.nan, dtype=np.float32)
    update_confidence = np.full(n_steps, np.nan, dtype=np.float32)
    train_loss = np.full(n_steps, np.nan, dtype=np.float32)
    update_applied = np.zeros(n_steps, dtype=np.float32)

    gains = np.asarray([config.init_kp, config.init_ki, config.init_kd], dtype=np.float32)
    y_scale = output_scale(config)

    for k in range(n_steps):
        if change_step is not None and k == change_step:
            apply_plant_gain_scale(plant, nominal_numerator=config.numerator, scale=float(config.plant_gain_scale_after))

        while pending and int(pending[0][0]) <= k:
            _, mature_feature = pending.popleft()
            replay.append((mature_feature, float(current_y) / y_scale))

        loss = train_predictor(model=model, optimizer=optimizer, replay=replay, config=config, rng=rng)
        train_loss[k] = loss

        current_setpoint = float(r[k])
        measurement = float(current_y + rng.normal(0.0, config.disturbance_std))
        gains_used = gains.copy()
        current_u, u_raw, control_error, integral, derivative_basis = pid_step(
            y=measurement,
            setpoint=current_setpoint,
            gains=gains_used,
            memory=memory,
            config=config,
        )
        u_history.append(float(current_u))
        feature = make_feature(
            y_history=y_history,
            u_history=u_history,
            setpoint=current_setpoint,
            error=control_error,
            integral=integral,
            derivative_basis=derivative_basis,
            gains=gains_used,
            config=config,
        )

        if len(replay) >= int(config.train_start_samples) and k >= int(config.online_update_start):
            pid_basis = np.asarray([control_error, integral, derivative_basis], dtype=np.float32)
            future_setpoint = float(r[min(k + horizon, n_steps - 1)])
            gains, update_info = predictor_sensitivity_update(
                model=model,
                feature=feature,
                gains=gains,
                pid_basis=pid_basis,
                setpoint=future_setpoint,
                u_raw=u_raw,
                config=config,
            )
            y_hat[k] = float(update_info["y_hat"])
            sigma_hat[k] = float(update_info["sigma"])
            critic_value[k] = float(update_info["value"])
            sensitivity[k] = float(update_info["sensitivity"])
            update_confidence[k] = float(update_info["update_confidence"])
            update_applied[k] = 1.0 if update_info["applied"] else 0.0

        pending.append((k + horizon, feature))

        current_y = plant.step(float(current_u + load_disturbance[k]))
        y_history.append(float(current_y))

        y[k] = float(current_y)
        u[k] = float(current_u)
        e[k] = float(current_setpoint - current_y)
        kp[k] = float(gains[0])
        ki[k] = float(gains[1])
        kd[k] = float(gains[2])

    rollout = finalize_rollout(t=t, r=r, y=y, u=u, e=e, gains=gains)
    rollout.update(
        {
            "kp": kp,
            "ki": ki,
            "kd": kd,
            "y_hat_horizon": y_hat,
            "sigma_horizon": sigma_hat,
            "critic_value": critic_value,
            "sensitivity_dy_du": sensitivity,
            "update_confidence": update_confidence,
            "train_loss": train_loss,
            "update_applied": update_applied,
            "load_disturbance": load_disturbance,
            "prediction_horizon": horizon,
            "history_window": int(config.history_window),
            "num_replay_samples": int(len(replay)),
            "num_gain_updates": int(np.sum(update_applied)),
        }
    )
    return rollout, model


def finalize_rollout(*, t: np.ndarray, r: np.ndarray, y: np.ndarray, u: np.ndarray, e: np.ndarray, gains: np.ndarray) -> dict:
    dt = float(t[1] - t[0]) if len(t) >= 2 else 0.0
    return {
        "t": t,
        "r": r,
        "y": y,
        "u": u,
        "e": e,
        "gains": np.asarray(gains, dtype=np.float32),
        "mse": float(np.mean(e**2)),
        "ise": float(np.sum(e**2) * dt),
        "iae": float(np.sum(np.abs(e)) * dt),
        "overshoot": float(np.max(np.maximum(y - r, 0.0))) if len(y) else 0.0,
        "terminal_error": float(e[-1]) if len(e) else 0.0,
        "final_y": float(y[-1]) if len(y) else 0.0,
        "final_u": float(u[-1]) if len(u) else 0.0,
        "max_abs_u": float(np.max(np.abs(u))) if len(u) else 0.0,
        "max_abs_y": float(np.max(np.abs(y))) if len(y) else 0.0,
    }


def metrics_summary(rollout: dict) -> dict:
    keys = ["mse", "ise", "iae", "overshoot", "terminal_error", "final_y", "final_u", "max_abs_u", "max_abs_y"]
    return {key: float(rollout[key]) for key in keys}


def save_plot(*, prior_rollout: dict, baseline_rollout: dict, online_rollout: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(15, 11))

    axes[0, 0].plot(prior_rollout["t"], prior_rollout["r"], "k--", linewidth=1.3, label="setpoint")
    axes[0, 0].plot(baseline_rollout["t"], baseline_rollout["y"], color="#777777", linewidth=1.3, label="baseline PID")
    axes[0, 0].plot(prior_rollout["t"], prior_rollout["y"], color="#2ca02c", linewidth=1.5, label="fixed frequency prior")
    axes[0, 0].plot(online_rollout["t"], online_rollout["y"], color="#1f77b4", linewidth=1.6, label="online sensitivity PID")
    axes[0, 0].set_title("Closed-Loop Output")
    axes[0, 0].set_ylabel("y")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    axes[0, 1].plot(baseline_rollout["t"], baseline_rollout["e"], color="#777777", linewidth=1.2, label="baseline PID")
    axes[0, 1].plot(prior_rollout["t"], prior_rollout["e"], color="#2ca02c", linewidth=1.3, label="fixed frequency prior")
    axes[0, 1].plot(online_rollout["t"], online_rollout["e"], color="#1f77b4", linewidth=1.4, label="online sensitivity PID")
    axes[0, 1].set_title("Tracking Error")
    axes[0, 1].set_ylabel("r - y")
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    axes[1, 0].plot(baseline_rollout["t"], baseline_rollout["u"], color="#777777", linewidth=1.1, label="baseline PID")
    axes[1, 0].plot(prior_rollout["t"], prior_rollout["u"], color="#2ca02c", linewidth=1.2, label="fixed frequency prior")
    axes[1, 0].plot(online_rollout["t"], online_rollout["u"], color="#1f77b4", linewidth=1.3, label="online sensitivity PID")
    axes[1, 0].set_title("Control Input")
    axes[1, 0].set_ylabel("u")
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    kp0 = float(online_rollout["kp"][0]) if len(online_rollout["kp"]) else 0.0
    ki0 = float(online_rollout["ki"][0]) if len(online_rollout["ki"]) else 0.0
    kd0 = float(online_rollout["kd"][0]) if len(online_rollout["kd"]) else 0.0
    axes[1, 1].plot(online_rollout["t"], online_rollout["kp"] - kp0, linewidth=1.4, label="Kp - Kp0")
    axes[1, 1].plot(online_rollout["t"], online_rollout["ki"] - ki0, linewidth=1.4, label="Ki - Ki0")
    axes[1, 1].plot(online_rollout["t"], online_rollout["kd"] - kd0, linewidth=1.4, label="Kd - Kd0")
    axes[1, 1].set_title("Online PID Gain Changes")
    axes[1, 1].set_ylabel("gain change")
    axes[1, 1].grid(True)
    axes[1, 1].legend()

    axes[2, 0].plot(online_rollout["t"], online_rollout["y"], color="#1f77b4", linewidth=1.4, label="actual y")
    axes[2, 0].plot(
        online_rollout["t"],
        online_rollout["y_hat_horizon"],
        color="#d62728",
        linewidth=1.0,
        alpha=0.8,
        label="mu horizon",
    )
    y_mu = np.asarray(online_rollout["y_hat_horizon"], dtype=float)
    y_sigma = np.asarray(online_rollout.get("sigma_horizon", np.full_like(y_mu, np.nan)), dtype=float)
    finite_sigma = np.isfinite(y_mu) & np.isfinite(y_sigma)
    if np.any(finite_sigma):
        axes[2, 0].fill_between(
            online_rollout["t"],
            y_mu - 3.0 * y_sigma,
            y_mu + 3.0 * y_sigma,
            where=finite_sigma,
            color="#d62728",
            alpha=0.12,
            label="mu +/- 3 sigma",
        )
    axes[2, 0].set_title("Predictor Horizon Output")
    axes[2, 0].set_xlabel("Time [s]")
    axes[2, 0].set_ylabel("y")
    axes[2, 0].grid(True)
    axes[2, 0].legend()

    axes[2, 1].plot(online_rollout["t"], online_rollout["sensitivity_dy_du"], linewidth=1.2, label="dy_hat/du")
    axes[2, 1].plot(online_rollout["t"], online_rollout["train_loss"], linewidth=1.2, label="predictor loss")
    axes[2, 1].plot(online_rollout["t"], online_rollout["sigma_horizon"], linewidth=1.0, alpha=0.8, label="sigma")
    axes[2, 1].plot(online_rollout["t"], online_rollout["update_confidence"], linewidth=1.0, label="confidence")
    axes[2, 1].plot(online_rollout["t"], online_rollout["update_applied"], linewidth=1.0, label="gain update flag")
    axes[2, 1].set_title("Predictor And Update Signals")
    axes[2, 1].set_xlabel("Time [s]")
    axes[2, 1].grid(True)
    axes[2, 1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def write_summary(*, config: OnlineSensitivityConfig, baseline_rollout: dict, prior_rollout: dict, online_rollout: dict, out_path: Path) -> None:
    summary = {
        "config": asdict(config),
        "prediction_horizon": int(online_rollout["prediction_horizon"]),
        "history_window": int(online_rollout["history_window"]),
        "initial_frequency_prior_gains": [float(config.init_kp), float(config.init_ki), float(config.init_kd)],
        "final_online_gains": [float(x) for x in np.asarray(online_rollout["gains"], dtype=float)],
        "baseline_metrics": metrics_summary(baseline_rollout),
        "fixed_frequency_prior_metrics": metrics_summary(prior_rollout),
        "online_sensitivity_metrics": metrics_summary(online_rollout),
        "num_replay_samples": int(online_rollout["num_replay_samples"]),
        "num_gain_updates": int(online_rollout["num_gain_updates"]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = build_config(args)
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    init_gains = np.asarray([config.init_kp, config.init_ki, config.init_kd], dtype=np.float32)
    baseline_gains = np.asarray([config.baseline_kp, config.baseline_ki, config.baseline_kd], dtype=np.float32)

    baseline_rollout = rollout_fixed_pid(config, baseline_gains)
    prior_rollout = rollout_fixed_pid(config, init_gains)
    online_rollout, _ = run_online_sensitivity_pid(config)

    plot_path = out_dir / "online_sensitivity_pid.png"
    summary_path = out_dir / "online_sensitivity_pid_summary.json"
    save_plot(
        prior_rollout=prior_rollout,
        baseline_rollout=baseline_rollout,
        online_rollout=online_rollout,
        out_path=plot_path,
    )
    write_summary(
        config=config,
        baseline_rollout=baseline_rollout,
        prior_rollout=prior_rollout,
        online_rollout=online_rollout,
        out_path=summary_path,
    )

    print(f"Saved plot: {plot_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Prediction horizon: {online_rollout['prediction_horizon']} steps")
    print(f"Initial frequency-prior gains: {init_gains.tolist()}")
    print(f"Final online gains: {online_rollout['gains'].tolist()}")
    print(f"Number of applied gain updates: {online_rollout['num_gain_updates']}")
    print("Fixed frequency-prior metrics:")
    for key, value in metrics_summary(prior_rollout).items():
        print(f"  {key}: {value:.6f}")
    print("Online sensitivity metrics:")
    for key, value in metrics_summary(online_rollout).items():
        print(f"  {key}: {value:.6f}")


if __name__ == "__main__":
    main()
