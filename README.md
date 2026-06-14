# SRAIL PID Environment Reproduction

This project reproduces the environment layer of the paper
"Autonomous PID Tuning: Two-Phase Reinforcement Learning Through Adversarial Imitation Learning Under Imperfect Demonstrations".

Current scope:

- second-order plant with pure input delay
- PID closed-loop simulation
- state/action/reward interface for RL
- simple demo script for visual verification

Notes:

- This project only implements the environment, not Phase 1 / Phase 2 training.
- The paper's PDF extraction was slightly ambiguous around the transfer-function formatting.
  Here we follow the common interpretation used in the paper context:
  `G(s) = 0.3 / (25 s^2 + 10 s + 1) * exp(-10 s)`.
- One environment `step()` corresponds to one full closed-loop rollout under a fixed PID triplet.
  This matches the paper's episode-level PID tuning setup better than changing PID gains at each inner simulation sample.

## Files

- `srail_env/config.py`: environment and simulation config
- `srail_env/plant.py`: second-order delayed plant
- `srail_env/pid.py`: PID controller
- `srail_env/env.py`: gym-like environment
- `demo_env_run.py`: one-shot rollout demo

## Quick start

```bash
cd /Users/yanghening/Documents/hening/codes/srail_pid_env_repro
python demo_env_run.py
```

If `matplotlib` is available, the script saves a diagnostic plot in the project directory.

