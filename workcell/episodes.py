"""Recordings of a few rounds, to watch how the controllers act while they learn.

A training run keeps, at every evaluation, the first round from the same few starts, and after it a few rounds of training that did not succeed in the skills in focus.
`python -m workcell evaluate <agent> --record 8` adds more. Each recording is a folder in <training run>/episodes/ with record.npz:
  scene_time (n), qpos (n x nq)          the positions of everything, about 10 times a second. joints: the names of the joints, in the order of qpos. qpos0: the positions in the model, where unused objects wait
  step_time (m), skill, reward, metrics (m x the measures)     for every transition. skill counts in skills, and metrics has the order of metric_names
and what record() of the simulator module adds. episodes.jsonl in the training run has one line for each: when, which skills, and how it ended.
"""
from __future__ import annotations

import json

import numpy as np
import torch

RATE = .1  # s between two recorded positions


class Film:
    """Follows some scenes and keeps rounds of them. Rounds calls begin, moved and dropped, and Scenes calls step after each control step."""

    def __init__(self, rounds, folder, kind, which, most, tries=1, wanted=None, **about):
        """which: numbers of the scenes. most: how many recordings to keep. tries: how many rounds of each scene to look at. wanted(ended): whether to keep a round."""
        self.rounds, self.folder, self.kind, self.which, self.most, self.wanted, self.about = rounds, folder, kind, which, most, wanted, about
        self.left, self.kept, self.tracks = {i: tries for i in which}, 0, {}
        self.scenes, self.dt = rounds.scenes, rounds.scenes.env.dt
        self.ids = torch.tensor(which, device=rounds.device)
        self.every = max(1, round(RATE / self.dt))

    @property
    def over(self):
        return self.kept >= self.most or not (self.tracks or any(self.left.values()))

    def look(self):
        """What is recorded of the scenes that are followed, now: name -> one row for each."""
        qpos = getattr(self.scenes.sim, "qpos", None)
        return {**({} if qpos is None else {"qpos": qpos[self.ids].clone()}), **{k: v.clone() for k, v in (self.scenes.record(self.scenes.env, self.ids) if self.scenes.record else {}).items()}}

    def begin(self, which=None):
        """A round has just begun in these scenes. None: in all."""
        new = [i for i in self.which if (which is None or i in which) and self.left[i] > 0]
        if not new or self.kept >= self.most:
            return
        now, r = self.look(), self.rounds
        for i in new:
            row = self.which.index(i)
            self.left[i] -= 1
            before = r.elapsed[i].item()  # Not 0 in a round that goes on from a saved state
            self.tracks[i] = {"row": row, "steps": 0, "start": before * r.interface.STEPS * self.dt, "time": [0], "frames": [{k: v[row] for k, v in now.items()}], "phase": [r.phase[i].clone()], "reward": [torch.zeros((), device=r.device)],
                              "metrics": [r.metrics[i].clone()], "replayed": r.replayed[i].item()}

    def step(self):
        """After a control step."""
        due = []
        for t in self.tracks.values():
            t["steps"] += 1
            if t["steps"] % self.every == 0:
                due.append(t)
        if due:
            self.add(due)

    def add(self, tracks):
        now = self.look()
        for t in tracks:
            t["time"].append(t["steps"])
            t["frames"].append({k: v[t["row"]] for k, v in now.items()})

    def moved(self, r, done):
        """After a transition, before the next round begins. r: what Rounds.advance returned."""
        for i, t in self.tracks.items():
            t["phase"].append(r["phase"][i])
            t["reward"].append(r["reward"][i])
            t["metrics"].append(self.rounds.metrics[i].clone())
        if not self.tracks:
            return
        for i in [i for i, end in zip(self.which, done[self.ids].tolist()) if end and i in self.tracks]:
            t = self.tracks.pop(i)
            if t["time"][-1] != t["steps"]:
                self.add([t])
            ended = {k: r[k][i].item() for k in ("success", "failure", "focus_done", "truncated")}
            ended["phase"] = r["phase"][i].item()
            if self.kept < self.most and (self.wanted is None or self.wanted(ended)):
                self.kept += 1
                self.save(i, t, ended)
        if self.kept >= self.most:
            self.tracks.clear()

    def dropped(self):
        """All rounds were broken off."""
        for i in self.tracks:
            self.left[i] += 1
        self.tracks.clear()

    def save(self, scene, t, ended):
        names, seconds = list(self.rounds.tree.index.leaf_order), self.rounds.interface.STEPS * self.dt
        model, phase = self.scenes.model, torch.stack(t["phase"]).clamp(max=len(names) - 1).cpu().numpy()
        frames = {k: torch.stack([f[k] for f in t["frames"]]).cpu().numpy() for k in t["frames"][0]}
        arrays = {k: v.round(5).astype(np.float32) if v.dtype.kind == "f" else v for k, v in frames.items()}
        if "qpos" in frames and model is not None:
            arrays |= {"joints": np.array([model.joint(j).name for j in range(model.njnt)]), "qpos0": model.qpos0.astype(np.float32)}
        reward = torch.stack(t["reward"]).cpu().numpy()
        number = 1
        while (folder := self.folder / "episodes" / f"{self.about['frames']}_{self.kind}_{number}").exists():
            number += 1
        folder.mkdir(parents=True)
        np.savez_compressed(folder / "record.npz", scene_time=np.array(t["time"]) * self.dt, step_time=np.arange(len(phase)) * seconds, skill=phase, reward=reward.astype(np.float32), metrics=torch.stack(t["metrics"]).cpu().numpy().astype(np.float32),
                            skills=np.array(names), metric_names=np.array(self.rounds.metric_names), **arrays)
        how = next((k for k, v in (("succeeded", ended["success"]), ("failed", ended["failure"]), ("skill_in_focus_completed", ended["focus_done"]), ("ran_out_of_time", ended["truncated"])) if v), "tree_completed_without_success")
        line = {"episode": folder.name, "kind": self.kind, "scene": scene, **self.about, "result": how, "ended_in": names[ended["phase"]], "began_in": names[phase[0]], "from_saved_state": t["replayed"], "seconds_before": round(t["start"], 2),
                "seconds": round(t["steps"] * self.dt, 2), "reward": round(float(reward.sum()), 4)}
        with (self.folder / "episodes.jsonl").open("a") as f:
            f.write(json.dumps(line) + "\n")
