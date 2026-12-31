"""Many scenes of the workcell at once, with states that can be saved and restored.

The simulator is a Python module with
  make(scenes, seed)   returns (sim, env). env.step(command) moves all scenes by one control step and returns (observations, over);
                       env.reset() starts all of them again; env.observe() returns the observations, a dictionary of tensors with one row per scene;
                       env.dt is the length of a control step in seconds
  settings(env)        optional: what a policy is told about its run
  record(env, which)   optional: what a recording of a round needs besides sim.qpos, for the scenes with these numbers: a dictionary of tensors with one row for each, see episodes.py
sim.model is the MuJoCo model, and sim.qpos, if it is there, its positions, with one row per scene. sim.wake(mask) is called, if it is there, for scenes whose state was replaced.

Everything that a scene remembers must be in tensors with one row per scene, as attributes of sim and env or of the objects, dictionaries and lists in them.
They are found by making the simulator twice, with different numbers of scenes: only what has one row per scene both times belongs to a scene.
"""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import sys
import types

import torch

SMALL = 3  # Scenes of the second simulator


def load(name):
    """A module by its name, or from a file."""
    if importlib.util.find_spec("warp"):  # Else it prints a line for every kernel
        import warp
        warp.config.log_level = warp.config.LOG_WARNING if hasattr(warp.config, "LOG_WARNING") else 30
    if not name.endswith(".py"):
        return importlib.import_module(name)
    path = Path(name).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(root, scenes, depth=4):
    """The path of every tensor with one row per scene that an object holds."""
    found, seen = set(), set()

    def walk(thing, path):
        if isinstance(thing, torch.Tensor):
            if thing.ndim and thing.shape[0] == scenes:
                found.add(path)
            return
        if len(path) > depth or id(thing) in seen:
            return
        if isinstance(thing, dict):
            items = thing.items()
        elif isinstance(thing, (list, tuple)):
            items = enumerate(thing)
        elif hasattr(thing, "__dict__") and not isinstance(thing, (type, types.ModuleType, types.FunctionType, types.MethodType, torch.Generator)) and type(thing).__module__.split(".")[0] not in ("warp", "mujoco", "mujoco_warp"):
            items = vars(thing).items()
        else:
            return
        seen.add(id(thing))
        for key, value in list(items):
            walk(value, (*path, key))

    walk(root, ())
    return found


def at(root, path):
    for key in path:
        root = root[key] if isinstance(root, (dict, list, tuple)) else getattr(root, key)
    return root


class Scenes:
    """The simulator together with the interface of the task, and copies of what their scenes remember."""

    film = None  # An episodes.Film that follows some of the scenes

    def __init__(self, module, interface_class, scenes, seed=0, extra=None):
        self.scenes, self.record = scenes, getattr(module, "record", None)
        self.sim, self.env = module.make(scenes, seed)
        self.device, self.model = torch.device(self.env.device), self.sim.model
        self.settings = {"control_dt": self.env.dt, **(module.settings(self.env) if hasattr(module, "settings") else {})}
        self.interface = interface_class(self.model, self.settings, scenes, self.device)
        sim, env = module.make(SMALL, seed)
        small = {"sim": sim, "env": env, "interface": interface_class(sim.model, self.settings, SMALL, self.device)}
        self.parts = {"sim": self.sim, "env": self.env, "interface": self.interface}
        both = sorted(rows(small, SMALL) & rows(self.parts, scenes), key=str)
        self.paths = list({id(at(self.parts, p)): p for p in both}.values())  # Each tensor once, also if two objects hold it
        del small, sim, env
        torch.cuda.empty_cache()

    def memory(self):
        """Bytes for one saved scene."""
        return sum(t[0].numel() * t.element_size() for t in (at(self.parts, p) for p in self.paths))

    def save(self, which):
        """Copies of the given scenes. which: their numbers."""
        return [at(self.parts, p)[which].clone() for p in self.paths]

    def restore(self, which, saved):
        """Puts saved scenes, one for each number in which, into the simulator."""
        for path, values in zip(self.paths, saved):
            at(self.parts, path)[which] = values
        if hasattr(self.sim, "wake"):
            mask = torch.zeros(self.scenes, dtype=torch.bool, device=self.device)
            mask[which] = True
            self.sim.wake(mask)

    def observe(self):
        return clean(self.env.observe())

    def start(self):
        """Starts all scenes again, with a first round in each. Returns the observations."""
        obs, everyone = clean(self.env.reset()), torch.ones(self.scenes, dtype=torch.bool, device=self.device)
        self.interface.reset(everyone, obs)
        self.interface.begin(everyone, obs)
        return obs

    @torch.no_grad()
    def step(self, action, obs):
        """One decision: the interface turns the action into commands for its number of control steps. Returns the observations and which scenes broke down."""
        broken = torch.zeros(self.scenes, dtype=torch.bool, device=self.device)
        for _ in range(self.interface.STEPS):
            command = self.interface.act(action, obs)
            bad = ~torch.isfinite(command).all(1)
            obs, over = self.env.step(torch.where(bad[:, None], 0.0, command))
            obs, broken = clean(obs), broken | bad | over
            if self.film is not None:
                self.film.step()
        return obs, broken


def clean(obs):
    return {k: v.float() if v.is_floating_point() else v for k, v in obs.items()}


class Bank:
    """The last few saved scenes of one kind, in a ring."""

    def __init__(self, capacity):
        self.capacity, self.size, self.next, self.total, self.values = capacity, 0, 0, 0, None

    def add(self, saved):
        n = len(saved[0])
        if n > self.capacity:
            saved, n = [v[-self.capacity:] for v in saved], self.capacity
        if self.values is None:
            self.values = [torch.empty((self.capacity, *v.shape[1:]), dtype=v.dtype, device=v.device) for v in saved]
        where = (torch.arange(n, device=saved[0].device) + self.next) % self.capacity
        for kept, new in zip(self.values, saved):
            kept[where] = new
        self.next, self.size, self.total = (self.next + n) % self.capacity, min(self.capacity, self.size + n), self.total + n

    def draw(self, count, generator):
        which = torch.randint(self.size, (count,), generator=generator, device=self.values[0].device)
        return [v[which] for v in self.values]
