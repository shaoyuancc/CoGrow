"""What a task interface must have. `python -m workcell new <file>` writes an empty one, and `python -m workcell check <file>` tries it out.

An interface is the class Interface in a Python file of its own. It says how a round of the task is measured, what the controllers see and how their
outputs move the robot. The same class serves training on the GPU, with many scenes, and the final policy, with one scene on the CPU. So it may only
import Python's own modules, PyTorch, NumPy and MuJoCo, and files next to it that EXTRA_FILES names.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys

import torch

FIELDS = ("METRICS", "FEATURES", "ACTIONS", "STEPS", "ROUND_SECONDS")
METHODS = ("reset", "begin", "look", "act")


def load(path):
    """The class Interface of a file, checked as far as that is possible without a simulator."""
    path = Path(path).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(f"interface_{hashlib.sha1(str(path).encode()).hexdigest()[:8]}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = getattr(module, "Interface", None)
    if cls is None:
        raise ValueError(f"{path} has no class Interface")
    if missing := [n for n in (*FIELDS, *METHODS) if not hasattr(cls, n)]:
        raise ValueError(f"Interface lacks {', '.join(missing)}")
    if not isinstance(cls.METRICS, dict) or not cls.METRICS or any(not isinstance(x, str) or not x.strip() for kv in cls.METRICS.items() for x in kv):
        raise ValueError("METRICS must give a description for the name of every metric")
    if reserved := {"native", "phase_bonus"} & set(cls.METRICS):
        raise ValueError(f"these names of metrics are taken: {', '.join(reserved)}")
    for name in ("FEATURES", "ACTIONS"):
        if not getattr(cls, name) or any(not isinstance(x, str) for x in getattr(cls, name)):
            raise ValueError(f"{name} must be a list with a name for every number")
    if type(cls.STEPS) is not int or cls.STEPS < 1 or cls.ROUND_SECONDS <= 0:
        raise ValueError("STEPS must be a positive integer and ROUND_SECONDS positive")
    cls.FACTS, cls.PRIOR, cls.ROUNDS, cls.EXTRA_FILES = (getattr(cls, n, d) for n, d in (("FACTS", ""), ("PRIOR", None), ("ROUNDS", None), ("EXTRA_FILES", ())))
    cls.SOURCE = path
    return cls


def horizon(cls, control_dt):
    """The most decisions in one round."""
    return max(1, round(cls.ROUND_SECONDS / (cls.STEPS * control_dt)))


def measure(interface, obs):
    """Features (scenes x features), metrics (scenes x metrics), and whether each round has succeeded or failed. The metrics are held to 0 to 1."""
    seen = interface.look(obs)
    if set(seen) != {"features", "metrics", "success", "failure"}:
        raise ValueError("look must return features, metrics, success and failure")
    if set(seen["metrics"]) != set(interface.METRICS):
        raise ValueError(f"look must return exactly these metrics: {', '.join(interface.METRICS)}")
    metrics = torch.stack([seen["metrics"][n].float() for n in interface.METRICS], 1)
    features, scenes = seen["features"].float(), len(metrics)
    if features.shape != (scenes, len(interface.FEATURES)):
        raise ValueError(f"features must be scenes x {len(interface.FEATURES)}, not {tuple(features.shape)}")
    success, failure = seen["success"].bool(), seen["failure"].bool()
    if success.shape != (scenes,) or failure.shape != (scenes,):
        raise ValueError("success and failure need one value for each scene")
    wrong = ~(torch.isfinite(features).all(1) & torch.isfinite(metrics).all(1))  # Such a scene has failed. The numbers must not reach the learner
    return torch.where(wrong[:, None], 0.0, features), torch.where(wrong[:, None], 0.0, metrics).clamp(0, 1), success & ~wrong & ~failure, failure | wrong
