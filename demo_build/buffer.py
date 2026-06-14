from __future__ import annotations

import csv
import pickle

from .transition import DemoTransition


class DemoBuffer:
    def __init__(self):
        self.transitions: list[DemoTransition] = []

    def add(self, transition: DemoTransition) -> None:
        self.transitions.append(transition)

    def extend(self, list_of_transitions: list[DemoTransition]) -> None:
        self.transitions.extend(list_of_transitions)

    def __len__(self) -> int:
        return len(self.transitions)

    def save_pickle(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.transitions, f)

    def save_summary_csv(self, path: str) -> None:
        fieldnames = [
            "scenario_id",
            "candidate_rank",
            "window_index",
            "source",
            "style_label",
            "operating_point_id",
            "setpoint",
            "delay_seconds",
            "disturbance_std",
            "numerator",
            "a2",
            "a1",
            "a0",
            "setpoint_level",
            "delay_level",
            "disturbance_level",
            "setpoint_profile",
            "scenario_bucket",
            "setpoint_values",
            "switch_fractions",
            "reward",
            "safe",
            "mse",
            "ise",
            "iae",
            "overshoot",
            "terminal_error",
            "coherence",
            "ms",
            "mt",
            "action_kp",
            "action_ki",
            "action_kd",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for transition in self.transitions:
                writer.writerow(
                    {
                        "scenario_id": transition.scenario_id,
                        "candidate_rank": transition.candidate_rank,
                        "window_index": transition.window_index,
                        "source": transition.source,
                        "style_label": transition.style_label,
                        "operating_point_id": transition.operating_point_id,
                        "setpoint": transition.setpoint,
                        "delay_seconds": transition.delay_seconds,
                        "disturbance_std": transition.disturbance_std,
                        "numerator": transition.numerator,
                        "a2": transition.a2,
                        "a1": transition.a1,
                        "a0": transition.a0,
                        "setpoint_level": transition.setpoint_level,
                        "delay_level": transition.delay_level,
                        "disturbance_level": transition.disturbance_level,
                        "setpoint_profile": transition.setpoint_profile,
                        "scenario_bucket": transition.scenario_bucket,
                        "setpoint_values": "|".join(str(v) for v in transition.setpoint_values),
                        "switch_fractions": "|".join(str(v) for v in transition.switch_fractions),
                        "reward": transition.reward,
                        "safe": transition.safe,
                        "mse": transition.mse,
                        "ise": transition.ise,
                        "iae": transition.iae,
                        "overshoot": transition.overshoot,
                        "terminal_error": transition.terminal_error,
                        "coherence": transition.coherence,
                        "ms": transition.ms,
                        "mt": transition.mt,
                        "action_kp": float(transition.action[0]),
                        "action_ki": float(transition.action[1]),
                        "action_kd": float(transition.action[2]),
                    }
                )
