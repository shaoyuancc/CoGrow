"""A made-up workcell for the tests: in each scene a point carries an object to a target, picks up the next one, and so on. It needs no GPU and no MuJoCo."""
from types import SimpleNamespace

import torch

BATCH = torch.arange(7)  # Has no scenes, whatever its size


class Env:
    dt, device = .05, "cpu"

    def __init__(self, scenes, seed):
        self.scenes, self.random, self.table = scenes, torch.Generator().manual_seed(seed), torch.zeros(1024, 2)
        self.at, self.object, self.target = (torch.zeros(scenes, 2) for _ in range(3))
        self.held, self.counts = torch.zeros(scenes, dtype=torch.bool), {"delivered": torch.zeros(scenes, dtype=torch.long)}
        self.steps = torch.zeros(scenes, dtype=torch.long)

    def place(self):
        return torch.rand(self.scenes, 2, generator=self.random) * 1.6 - .8

    def reset(self):
        self.at, self.object, self.target = self.place(), self.place(), self.place()
        self.held[:], self.steps[:], self.counts["delivered"][:] = False, 0, 0
        return self.observe()

    def step(self, command):
        self.at = (self.at + self.dt * command.clamp(-2, 2)).clamp(-1, 1)
        self.held = self.held | ((self.at - self.object).norm(dim=1) < .1)
        self.object = torch.where(self.held[:, None], self.at, self.object)
        there = self.held & ((self.object - self.target).norm(dim=1) < .1)
        self.counts["delivered"] += there
        self.object = torch.where(there[:, None], self.place(), self.object)
        self.held = self.held & ~there
        self.steps += 1
        return self.observe(), torch.zeros(self.scenes, dtype=torch.bool)

    def observe(self):
        return {"time": self.steps * self.dt, "at": self.at.clone(), "object": self.object.clone(), "target": self.target.clone(), "held": self.held.clone(), "delivered": self.counts["delivered"].clone()}


def make(scenes, seed):
    return SimpleNamespace(model=None), Env(scenes, seed)


def settings(env):
    return {"speed": 2.0}
