"""Rounds of the task in many scenes at once, as one vectorised environment for Stable-Baselines3.

The rules are those of CoGrow's robot environment (robocasa/cogrow/robotics/environment.py), for all scenes at once and for a whole skill tree:
the skill that acts gives the weights of the potential shaping; a completed skill hands over the live scene to the next; states in which a skill
was entered are kept and replayed while it is in focus. What is new here is that a scene goes on with the next round when one has succeeded.
"""
from __future__ import annotations

from copy import deepcopy

from gymnasium import spaces
import numpy as np
from stable_baselines3.common.vec_env import VecEnv
import torch

from workcell.interface import horizon, measure
from workcell.simulation import Bank
from workcell.tree import MAX_LEAVES, TreeRuntime

ENDS = ("succeeded", "failed", "ran_out_of_time")


class Rounds(VecEnv):
    def __init__(self, scenes, curriculum, config, seed=0, fresh=2, entries=128):
        """scenes: a simulation.Scenes. fresh: how many times all scenes are started again, to have different starts. entries: how many states are kept for each skill."""
        self.scenes, self.interface, self.device, W = scenes, scenes.interface, scenes.device, scenes.scenes
        self.metric_names = list(self.interface.METRICS)
        self.horizon = horizon(self.interface, scenes.env.dt)
        super().__init__(W, spaces.Dict({"state": spaces.Box(-np.inf, np.inf, (len(self.interface.FEATURES),), np.float32), "phase_id": spaces.Box(0, MAX_LEAVES - 1, (1,), np.int64)}),
                         spaces.Box(-1, 1, (len(self.interface.ACTIONS),), np.float32))
        self.random = torch.Generator(self.device).manual_seed(seed)
        everyone = torch.arange(W, device=self.device)
        scenes.start()
        self.tests = scenes.save(everyone)  # Never used for training
        self.fresh = Bank(fresh * W)
        for _ in range(fresh):
            scenes.start()
            self.fresh.add(scenes.save(everyone))
        self.capacity, self.entries, self.evaluated = entries, {}, 0
        self.phase = torch.zeros(W, dtype=torch.long, device=self.device)
        self.elapsed, self.streak, self.replayed = self.phase.clone(), self.phase.clone(), torch.zeros(W, dtype=torch.bool, device=self.device)
        self.set_curriculum(curriculum, config)

    # ---- What the planner decides
    def set_curriculum(self, curriculum, config):
        """Takes effect at once. Call reset() afterwards. Entry states stay only for skills whose way there and whose condition are unchanged."""
        old = getattr(self, "curriculum", None)
        self.curriculum, self.config = deepcopy(curriculum), dict(config)
        self.tree = TreeRuntime(curriculum, self.metric_names, self.device)
        reward = lambda f: torch.tensor([f(s["reward"]) for s in self.tree.skills], dtype=torch.float32, device=self.device)
        self.weights, self.native, self.bonus = reward(lambda r: [r.get(n, 0.0) for n in self.metric_names]), reward(lambda r: r["native"]), reward(lambda r: r["phase_bonus"])
        conditions = lambda c: {s["name"]: s["success_condition"] for s in c["skills"]}
        if old is None or old["tree"] != curriculum["tree"] or conditions(old) != conditions(curriculum):
            self.entries = {}
        self.set_focus(curriculum["tree"]["node_id"])
        self.clear_statistics()

    def set_focus(self, node_id):
        self.focus, (self.first, self.last) = node_id, self.tree.index.span(node_id)
        self.whole = node_id == self.curriculum["tree"]["node_id"]
        self.clear_focus()

    # ---- Starts of rounds
    def look(self, obs):
        return measure(self.interface, obs)

    def reset(self):
        """Every scene begins a round, from its start or, if a later skill is in focus, from a state in which that was entered."""
        self.restart(torch.arange(self.num_envs, device=self.device))
        if self.scenes.film is not None:
            self.scenes.film.dropped()
            self.scenes.film.begin()
        return self.seen()

    def restart(self, which):
        again = torch.zeros(len(which), dtype=torch.bool, device=self.device)
        if not self.whole and self.first > 0 and self.entry_bank() is not None:
            again = torch.rand(len(which), generator=self.random, device=self.device) < self.config["frontier_reset_probability"]
        if again.any():
            self.replay(which[again])
        if not again.all():
            self.start(which[~again], self.fresh)

    def start(self, which, bank, saved=None):
        """New rounds from the start of a scene."""
        self.scenes.restore(which, bank.draw(len(which), self.random) if saved is None else saved)
        self.elapsed[which] = self.streak[which] = 0
        self.replayed[which] = False
        self.enter(which)

    def enter(self, which):
        """Finds the first skill of rounds that have just begun."""
        self.obs = self.scenes.observe()
        self.features, self.metrics, success, _ = self.look(self.obs)
        self.phase[which] = self.tree.start(self.metrics, success)[which]

    def replay(self, which):
        """Rounds that go on from a state in which the skill in focus was entered. The time of the round so far still counts."""
        *saved, elapsed, phase = self.entry_bank().draw(len(which), self.random)
        self.scenes.restore(which, saved)
        self.elapsed[which], self.phase[which], self.replayed[which], self.streak[which] = elapsed, phase, True, 0
        self.obs = self.scenes.observe()
        self.features, self.metrics, _, _ = self.look(self.obs)

    def entry_bank(self):
        """Of the skill with which the focus begins. An xor in focus begins with one of several: then the bank is drawn by how often each was entered."""
        banks = [self.entries[p] for p in self.entry_phases if p in self.entries and self.entries[p].size]
        if not banks:
            return None
        share = torch.tensor([float(b.total) for b in banks])
        return banks[torch.multinomial(share, 1).item()]

    @property
    def entry_phases(self):
        tree = self.tree.index

        def first(node):
            kind, children = tree.nodes[node]["type"], tree.children[node]
            return [tree.leaf_order.index(tree.nodes[node]["phase"])] if kind == "phase" else first(children[0]) if kind == "seqand" else [x for c in children for x in first(c)]
        return first(self.focus)

    def keep_entries(self, which):
        """Keeps the states of scenes in which a skill was just entered from another one."""
        for phase in self.phase[which].unique().tolist():
            some = which[self.phase[which] == phase]
            self.entries.setdefault(phase, Bank(self.capacity)).add([*self.scenes.save(some), self.elapsed[some].clone(), self.phase[some].clone()])

    # ---- One decision
    testing = False

    def advance(self, action):
        """Moves all scenes by one decision. Returns what the learner needs, as tensors."""
        phase, before = self.phase.clone(), self.metrics
        self.obs, broken = self.scenes.step(action.clamp(-1, 1), self.obs)
        self.features, self.metrics, success, failure = self.look(self.obs)
        success, failure = success & ~broken, failure | broken
        self.phase, completed = self.tree.advance(phase, self.metrics, success)
        self.elapsed += 1
        in_focus = completed[:, self.first:self.last + 1].any(1) & (self.phase > self.last)
        focus_done = in_focus & ~failure if not (self.whole or self.testing) else torch.zeros_like(success)
        terminated = success | failure | focus_done | (self.phase >= self.tree.leaves)
        truncated = (self.elapsed >= self.horizon) & ~terminated
        potential = torch.where(terminated[:, None], 0.0, self.metrics)
        shaping = self.config["dense_reward_scale"] * (self.weights[phase] * (self.config["gamma"] * potential - before)).sum(1)
        reward = self.native[phase] * success + torch.where(failure, 0.0, (completed * self.bonus).sum(1)) + shaping
        return {"phase": phase, "reward": reward, "success": success, "failure": failure, "focus_done": focus_done, "terminated": terminated, "truncated": truncated,
                "completed": completed, "entered": (self.phase != phase) & ~terminated & ~truncated}

    def go_on(self, done, success):
        """Begins the next round in the marked scenes."""
        which = done.nonzero()[:, 0]
        if not len(which):
            return
        self.streak = torch.where(success, self.streak + 1, self.streak)
        live = done & success
        if self.interface.ROUNDS is not None and not self.testing:
            live &= self.streak < self.interface.ROUNDS
        if live.any():  # As in the real use of the policy, the scene stays as it is
            self.interface.begin(live, self.obs)
            self.elapsed[live], self.replayed[live] = 0, False
            self.enter(live.nonzero()[:, 0])
        rest = (done & ~live).nonzero()[:, 0]
        if len(rest) and not self.testing:
            self.restart(rest)

    def seen(self):
        return {"state": self.features.cpu().numpy(), "phase_id": self.phase.clamp(max=self.tree.leaves - 1)[:, None].cpu().numpy()}

    def step_async(self, actions):
        self.actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)

    def step_wait(self):
        r = self.advance(self.actions)
        done = r["terminated"] | r["truncated"]
        self.count(r, done)
        self.keep_entries(r["entered"].nonzero()[:, 0])
        infos = [{} for _ in range(self.num_envs)]
        if done.any():
            last = self.seen()
            for i, cut in zip(done.nonzero()[:, 0].tolist(), r["truncated"][done].tolist()):
                infos[i] = {"terminal_observation": {k: v[i] for k, v in last.items()}, "TimeLimit.truncated": cut}
        film = self.scenes.film
        if film is not None:
            film.moved(r, done)
        if done.any():
            self.go_on(done, r["success"])
        if film is not None:
            film.begin(done.nonzero()[:, 0].tolist())
            if film.over:
                self.scenes.film = None
        return self.seen(), r["reward"].cpu().numpy(), done.cpu().numpy(), infos

    # ---- What the planner gets to see
    def clear_statistics(self):
        L, M, A = self.tree.leaves, len(self.metric_names), len(self.interface.ACTIONS)
        zeros = lambda *shape: torch.zeros(shape, dtype=torch.float64, device=self.device)
        self.frames, self.completions, self.entered = zeros(L), zeros(L), zeros(L)
        self.sums, self.largest, self.entry_sums = zeros(L, M), zeros(L, M), zeros(L, M)
        self.action_sums, self.action_full = zeros(L, A), zeros(L, A)
        self.ended = {kind: {end: zeros(L) for end in ENDS} for kind in ("fresh", "replayed")}  # By the skill that acted at the end of the round
        self.success_steps, self.reward_sums = zeros(1), zeros(L)

    def clear_focus(self):
        self.focus_rounds = self.focus_successes = 0

    def count(self, r, done):
        phase, one = r["phase"], torch.ones(self.num_envs, dtype=torch.float64, device=self.device)
        self.frames.index_add_(0, phase, one)
        self.reward_sums.index_add_(0, phase, r["reward"].double())
        self.sums.index_add_(0, phase, self.metrics.double())
        self.largest.scatter_reduce_(0, phase[:, None].expand_as(self.metrics), self.metrics.double(), "amax")
        self.action_sums.index_add_(0, phase, self.actions.clamp(-1, 1).abs().double())
        self.action_full.index_add_(0, phase, (self.actions.abs() >= 1).double())
        self.completions += r["completed"].sum(0)
        new = r["entered"]
        self.entered.index_add_(0, self.phase[new], one[new])
        self.entry_sums.index_add_(0, self.phase[new], self.metrics[new].double())
        late = r["truncated"]
        for kind, those in (("fresh", ~self.replayed), ("replayed", self.replayed)):
            for end, which in zip(ENDS, (r["success"], r["failure"], late)):
                self.ended[kind][end].index_add_(0, phase, (which & those).double())
        self.success_steps += self.elapsed[r["success"]].sum()
        good = r["success"] if self.whole else r["focus_done"]
        self.focus_rounds += int((done & (phase >= self.first)).sum())  # Only rounds that came as far as the skills in focus
        self.focus_successes += int(good.sum())

    def statistics(self):
        """Since the last change of the curriculum, in training."""
        names, seconds = list(self.tree.index.leaf_order), self.interface.STEPS * self.scenes.env.dt
        per = lambda sums, n, labels: {k: round(v / n, 4) for k, v in zip(labels, sums.tolist())} if n else None
        skills = []
        for i, name in enumerate(names):
            n, e = self.frames[i].item(), self.entered[i].item()
            skills.append({"name": name, "transitions": int(n), "entered_from_another_skill": int(e), "completions": int(self.completions[i].item()), "mean_reward": round(self.reward_sums[i].item() / n, 5) if n else None,
                           "mean_metrics": per(self.sums[i], n, self.metric_names), "largest_metrics": per(self.largest[i], min(n, 1), self.metric_names), "mean_metrics_on_entry": per(self.entry_sums[i], e, self.metric_names),
                           "mean_absolute_action": per(self.action_sums[i], n, self.interface.ACTIONS), "share_of_actions_at_the_limit": per(self.action_full[i], n, self.interface.ACTIONS),
                           **{f"{kind}_rounds_that_{end}_here": int(self.ended[kind][end][i].item()) for kind in self.ended for end in ENDS}})
        total = lambda kind, end: int(self.ended[kind][end].sum().item())
        whole = {kind: {end: total(kind, end) for end in ENDS} for kind in self.ended}
        good = sum(whole[k]["succeeded"] for k in whole)
        return {"skills": skills, "whole_rounds": whole, "mean_seconds_of_a_round_that_succeeded": round(self.success_steps.item() * seconds / good, 2) if good else None,
                "entry_states": {names[p]: {"kept": b.size, "seen": b.total} for p, b in sorted(self.entries.items())}}

    # ---- Fresh rounds, to compare agents
    @torch.no_grad()
    def evaluate(self, act, curriculum, rounds=2, count=None, film=None):
        """Every scene plays so many rounds one after the other, from starts that are the same each time and are never trained on. A scene that fails starts again. act(features, phase) gives actions.
        film: an episodes.Film for some of the rounds. Training is not disturbed: all scenes are put back as they were."""
        everyone, W = torch.arange(self.num_envs, device=self.device), self.num_envs
        count = min(count or W, W)
        names = ("phase", "elapsed", "streak", "replayed", "features", "metrics", "tree", "obs")
        kept, state = {n: getattr(self, n) for n in names}, self.scenes.save(everyone)
        training_film, self.scenes.film = self.scenes.film, film
        self.testing, self.tree = True, TreeRuntime(curriculum, self.metric_names, self.device)
        self.phase, self.elapsed, self.streak, self.replayed = (kept[n].clone() for n in names[:4])
        played, ends, used = torch.zeros(W, dtype=torch.long, device=self.device), {e: 0 for e in ENDS}, 0
        ended_in = torch.zeros(self.tree.leaves, dtype=torch.long, device=self.device)
        sums, steps, by_round = torch.zeros(len(self.metric_names), device=self.device), 0, torch.zeros(rounds, dtype=torch.long, device=self.device)
        try:
            self.start(everyone, None, self.tests)
            if film is not None:
                film.begin()
            for _ in range(rounds * self.horizon):
                counts = (played < rounds) & (everyone < count)
                if not counts.any():
                    break
                r = self.advance(act(self.features, self.phase.clamp(max=self.tree.leaves - 1)))
                used += int(counts.sum())
                done = r["terminated"] | r["truncated"]
                if self.scenes.film is not None:
                    film.moved(r, done)
                    self.scenes.film = None if film.over else film
                for end, which in zip(ENDS, (r["success"], r["failure"], r["truncated"])):
                    ends[end] += int((which & counts).sum())
                now = done & counts
                sums += self.metrics[now].sum(0)
                ended_in.index_add_(0, r["phase"][now & ~r["success"]], torch.ones_like(everyone)[now & ~r["success"]])
                steps += int(self.elapsed[r["success"] & counts].sum())
                by_round.index_add_(0, played[now & r["success"]], torch.ones_like(everyone)[now & r["success"]])
                played = played + done
                self.go_on(done, r["success"])
                if (rest := (done & ~r["success"]).nonzero()[:, 0]).numel():
                    self.start(rest, None, [v[rest] for v in self.tests])
        finally:
            self.testing, self.scenes.film = False, training_film
            for n in names:
                setattr(self, n, kept[n])
            self.scenes.restore(everyone, state)
            self.obs = self.scenes.observe()
        total, seconds = max(1, sum(ends.values())), self.interface.STEPS * self.scenes.env.dt
        self.evaluated += used
        return {"episodes": total, "successes": ends["succeeded"], "success_rate": ends["succeeded"] / total, **{f"rounds_that_{e}": n for e, n in ends.items() if e != "succeeded"},
                "success_rate_by_round": [round(x / count, 4) for x in by_round.tolist()], "mean_seconds_of_a_round_that_succeeded": round(steps * seconds / ends["succeeded"], 2) if ends["succeeded"] else None,
                "unsuccessful_rounds_ended_in": dict(zip(self.tree_names(curriculum), ended_in.tolist())), "mean_metrics_at_the_end": dict(zip(self.metric_names, (sums / total).round(decimals=4).tolist())), "transitions": used}

    @staticmethod
    def tree_names(curriculum):
        from workcell.tree import TreeIndex
        return TreeIndex(curriculum["tree"]).leaf_order

    # ---- The rest of VecEnv
    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
