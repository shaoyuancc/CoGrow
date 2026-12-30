"""A trained agent as one policy for one scene, on the CPU. `python -m workcell export` copies this file into the submission as policy.py, next to
interface.py, tree.py, agent.json and heads.npz. It needs nothing else of CoGrow.

The policy goes through the skill tree round after round until its time is over. Each skill's controller acts on what the interface measures.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from interface import Interface  # noqa: E402
from tree import TreeRuntime  # noqa: E402


class Policy:
    def __init__(self, model, settings):
        agent = json.loads((HERE / "agent.json").read_text())
        with np.load(HERE / "heads.npz") as f:
            self.net = {k: f[k] for k in f.files}
        self.stochastic, self.random = not agent["deterministic"], np.random.default_rng(agent.get("seed", 0))
        self.interface, self.metrics = Interface(model, settings, 1, torch.device("cpu")), agent["metrics"]
        self.tree = TreeRuntime(agent["curriculum"], self.metrics)
        self.horizon = max(1, round(self.interface.ROUND_SECONDS / (self.interface.STEPS * settings["control_dt"])))
        self.which, self.steps, self.action = torch.ones(1, dtype=torch.bool), 0, None
        self.rounds = {"succeeded": 0, "failed": 0, "ran_out_of_time": 0}

    def look(self, obs):
        seen = self.interface.look(obs)
        metrics = torch.stack([seen["metrics"][n].float() for n in self.metrics], 1).nan_to_num(0.0).clamp(0, 1)
        return seen["features"].float().nan_to_num(0.0), metrics, seen["success"].bool() & ~seen["failure"].bool(), seen["failure"].bool()

    def decide(self, features, phase):
        x, net = features[0].numpy(), self.net
        x = np.tanh(net["shared_weight"] @ x + net["shared_bias"])
        for layer in range(2):
            x = np.tanh(net[f"weight_{layer}"][phase] @ x + net[f"bias_{layer}"][phase])
        x = net["weight_2"][phase] @ x + net["bias_2"][phase]
        if self.stochastic:
            x = x + np.exp(net["log_std"][phase]) * self.random.standard_normal(len(x), dtype=np.float32)
        return torch.from_numpy(np.clip(x, -1, 1).astype(np.float32))[None]

    @torch.no_grad()
    def __call__(self, seen):
        obs = {k: torch.as_tensor(np.asarray(v))[None] for k, v in seen.items()}
        obs = {k: v.float() if v.is_floating_point() else v for k, v in obs.items()}
        if self.steps % self.interface.STEPS == 0:
            decisions = self.steps // self.interface.STEPS
            if self.action is None:
                self.interface.reset(self.which, obs)
                self.new_round(obs)
            else:
                features, metrics, success, failure = self.look(obs)
                self.phase, _ = self.tree.advance(self.phase, metrics, success)
                late = decisions >= self.horizon
                if success or failure or late:
                    end = "succeeded" if success else "failed" if failure else "ran_out_of_time"
                    self.rounds[end] += 1
                    print(f"round {sum(self.rounds.values())} {end} after {decisions * self.interface.STEPS} steps, in {self.names()}", flush=True)
                    self.new_round(obs)
            features, *_ = self.look(obs)
            self.action = self.decide(features, min(int(self.phase), self.tree.leaves - 1))
        self.steps += 1
        return self.interface.act(self.action, obs)[0].double().numpy()

    def new_round(self, obs):
        self.interface.begin(self.which, obs)
        self.steps = 0
        _, metrics, success, _ = self.look(obs)
        self.phase = self.tree.start(metrics, success)

    def names(self):
        return self.tree.index.leaf_order[min(int(self.phase), self.tree.leaves - 1)]
