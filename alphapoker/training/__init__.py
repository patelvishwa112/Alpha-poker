"""Pure self-play RL trainer, stress-test auditor, and benchmark agents."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "StressScenario": (".auditor", "StressScenario"),
    "audit_model": (".auditor", "audit_model"),
    "build_stress_scenarios": (".auditor", "build_stress_scenarios"),
    "compute_feedback_adjustments": (".auditor", "compute_feedback_adjustments"),
    "BaseAgent": (".baselines", "BaseAgent"),
    "CallingStationAgent": (".baselines", "CallingStationAgent"),
    "LAGAgent": (".baselines", "LAGAgent"),
    "NeuralPolicyAgent": (".baselines", "NeuralPolicyAgent"),
    "RandomAgent": (".baselines", "RandomAgent"),
    "TAGAgent": (".baselines", "TAGAgent"),
    "evaluate_model": (".evaluator", "evaluate_model"),
    "run_benchmark_match": (".evaluator", "run_benchmark_match"),
    "SelfPlayTrainer": (".trainer", "SelfPlayTrainer"),
    "TrainConfig": (".trainer", "TrainConfig"),
}


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    "BaseAgent",
    "CallingStationAgent",
    "LAGAgent",
    "NeuralPolicyAgent",
    "RandomAgent",
    "SelfPlayTrainer",
    "StressScenario",
    "TAGAgent",
    "TrainConfig",
    "audit_model",
    "build_stress_scenarios",
    "compute_feedback_adjustments",
    "evaluate_model",
    "run_benchmark_match",
]
