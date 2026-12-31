"""The loop around PPO: focus queue, reviews by the planner while training goes on, and the comparison of the agent before and after a revision.

Schedules and rules are those of CoGrow's robot and Craftax controllers (cogrow_core/training/robocasa_control.py, craftax/cogrow/craftax/online_control.py)
and of the paper's appendix C.5: a revised agent is kept if it does at least as well as the one before on the same fresh starts, otherwise the old one comes back.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import shutil
import time

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
import torch

from workcell import planner
from workcell.curriculum import apply_decision, same_structure
from workcell.episodes import Film

GRADUATION, MINIMUM_ROUNDS = .3, 64
EVALUATION_SEED = 70_000_000
FAILURES, LOOKS = 2, 5  # Rounds of training that did not succeed to record after an evaluation, and how many rounds of a scene to look at for that


def write(path, value):
    path = Path(path)
    new = path.with_name(path.name + ".new")
    new.write_text(json.dumps(value, indent=2) + "\n")
    new.replace(path)


def save_agent(folder, policy, curriculum, config, interface, **more):
    """A checkpoint: the controllers with their optimizer, the curriculum, and the interface that they were trained with."""
    folder = Path(folder)
    new = folder.with_name(folder.name + ".new")
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)
    torch.save({"policy": policy.state_dict(), "optimizer": policy.optimizer.state_dict()}, new / "policy.pt")
    write(new / "agent.json", {"curriculum": curriculum, "config": config, "metrics": list(interface.METRICS), "features": list(interface.FEATURES), "actions": list(interface.ACTIONS), **more})
    source = Path(interface.SOURCE)
    shutil.copyfile(source, new / "interface.py")
    for name in interface.EXTRA_FILES:
        (new / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source.parent / name, new / name)
    shutil.rmtree(folder, ignore_errors=True)
    new.rename(folder)


class Control(BaseCallback):
    def __init__(self, args, rounds, curriculum, config, ask=planner.ask):
        super().__init__()
        self.args, self.rounds, self.curriculum, self.config, self.ask = args, rounds, deepcopy(curriculum), dict(config), ask
        self.output, self.total, self.began = args.output, args.total_frames, time.monotonic()
        self.stop, self.history, self.decisions, self.comparisons = "", [], [], []
        self.calls, self.memory, self.future = 0, "", None
        self.pool = ThreadPoolExecutor(1) if args.max_calls else None
        self.next_review, self.next_evaluation, self.last_progress = self.total // 16, self.total // 16, 0
        self.focus_index = self.focus_start = 0
        self.incumbent, self.best, self.best_frame = None, -1.0, None
        interface = rounds.interface
        self.facts = planner.facts(interface, rounds.scenes.env.dt, rounds.horizon)
        self.rules = {"graduation": GRADUATION, "minimum_rounds": MINIMUM_ROUNDS, "focus_frames": self.total // 8, "probation": self.total // 32, "paired": args.eval_rounds * rounds.num_envs}

    # ---- Records
    @property
    def frames(self):
        """All transitions, also those of evaluations and comparisons: they use up the budget too."""
        return int(self.model.num_timesteps) + self.rounds.evaluated

    def emit(self, event, **data):
        row = {"event": event, "frames": self.frames, "seconds": round(time.monotonic() - self.began, 1), **data}
        with (self.output / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        short = {k: v for k, v in row.items() if k not in ("decision", "statistics")}
        print(json.dumps(short), flush=True)
        return row

    def manifest(self, status="running"):
        write(self.output / "manifest.json", {"status": status, "frames": self.frames, "total_budget": self.total, "seconds": round(time.monotonic() - self.began, 1), "best_development_success": self.best, "best_frame": self.best_frame,
              "planner_calls": self.calls, "focus": self.focus, "curriculum": self.curriculum, "config": self.config, "development_history": self.history, "comparisons": self.comparisons, "decisions": self.decisions})

    def save(self, label, **more):
        save_agent(self.output / label, self.model.policy, self.curriculum, self.config, self.rounds.interface, frames=self.frames, **more)

    # ---- Stable-Baselines3 calls these
    def _on_training_start(self):
        self.manifest()

    def _on_step(self):
        if not self.stop and self.args.minutes and time.monotonic() - self.began >= 60 * self.args.minutes:
            self.stop = "time"
        if not self.stop and self.frames >= self.total:
            self.stop = "budget"
        return not self.stop

    def _on_rollout_start(self):
        if self.frames - self.last_progress >= max(self.total // 200, 1):
            new, seconds = self.frames - self.last_progress, time.monotonic() - getattr(self, "last_time", self.began)
            self.last_progress, self.last_time = self.frames, time.monotonic()
            now = self.rounds.statistics()
            whole = now["whole_rounds"]
            skills = [{"name": s["name"], "completed": s["completions"], "not_completed": sum(s[f"{kind}_rounds_that_{end}_here"] for kind in ("fresh", "replayed") for end in ("failed", "ran_out_of_time"))} for s in now["skills"]]
            self.emit("training_progress", learner_frames=int(self.model.num_timesteps), revision=self.curriculum["revision"], skills=skills, focus=self.focus, focus_rounds=self.rounds.focus_rounds, focus_successes=self.rounds.focus_successes, rounds=whole, transitions_per_second=round(new / max(seconds, 1e-6)))
            self.manifest()
        self.apply_ready()
        self.advance_focus()
        if self.frames >= self.next_evaluation:
            self.development()
        self.compare()
        self.review()

    # ---- Focus
    @property
    def focus(self):
        return self.curriculum["focus_node_ids"][self.focus_index]

    def begin_focus(self):
        self.rounds.set_focus(self.focus)
        self.focus_start = self.frames
        self.watch_training()
        self.model._last_obs = self.rounds.reset()
        self.model._last_episode_starts = np.ones(self.rounds.num_envs, dtype=bool)

    def advance_focus(self):
        if self.focus_index == len(self.curriculum["focus_node_ids"]) - 1:
            return
        n, good = self.rounds.focus_rounds, self.rounds.focus_successes
        graduated, expired = n >= MINIMUM_ROUNDS and good / n >= GRADUATION, self.frames - self.focus_start >= self.total // 8
        if graduated or expired:
            self.emit("focus_finished", focus=self.focus, rounds=n, successes=good, reason="success" if graduated else "budget")
            self.focus_index += 1
            self.begin_focus()

    # ---- Evaluation
    def evaluate(self, policy=None, curriculum=None, film=None):
        """The current agent, or another one, on the fixed fresh starts, with the same random numbers each time."""
        policy, random = policy or self.model.policy, torch.Generator(self.rounds.device).manual_seed(EVALUATION_SEED)
        policy.set_training_mode(False)
        return self.rounds.evaluate(lambda x, phase: policy.act(x, phase, random), curriculum or self.curriculum, self.args.eval_rounds, film=film)

    def development(self):
        result = {"revision": self.curriculum["revision"], **self.evaluate(film=self.film("evaluation", range(self.args.episodes)))}
        self.history.append({"frames": self.frames, **result})
        self.emit("development_evaluation", **result)
        if result["success_rate"] > self.best:
            self.best, self.best_frame = result["success_rate"], self.frames
            self.save("best", development=result)
        self.save("latest", development=result)
        self.watch_training()
        self.next_evaluation = self.frames + max(self.total // 16, 10 * result["transitions"])
        self.manifest()
        return result

    # ---- Recordings
    def film(self, kind, which, most=None, **more):
        which = [i for i in which if i < self.rounds.num_envs]
        return Film(self.rounds, self.output, kind, which, len(which) if most is None else most, frames=self.frames, revision=self.curriculum["revision"], focus=self.focus, **more) if which else None

    def watch_training(self):
        """Records the next rounds of training that came to the skills in focus and did not complete them."""
        rounds = self.rounds
        missed = lambda ended: ended["phase"] >= rounds.first and not (ended["success"] or ended["focus_done"])
        last = range(max(0, rounds.num_envs - self.args.episodes), rounds.num_envs)
        rounds.scenes.film = self.film("training", last, FAILURES, tries=LOOKS, wanted=missed)

    # ---- The agent before and after a revision
    def capture(self):
        return deepcopy({"policy": self.model.policy.state_dict(), "optimizer": self.model.policy.optimizer.state_dict(), "curriculum": self.curriculum, "config": self.config, "frames": self.frames})

    def compare(self, now=False):
        if self.incumbent is None or not now and not (self.rounds.whole and self.frames - self.focus_start >= self.total // 32):
            return
        candidate, old = self.capture(), self.incumbent
        new_result = self.evaluate()
        self.model.policy.load_state_dict(old["policy"])
        old_result = self.evaluate(curriculum=old["curriculum"])
        kept = new_result["successes"] >= old_result["successes"]
        if kept:
            self.model.policy.load_state_dict(candidate["policy"])
        else:
            self.model.policy.optimizer.load_state_dict(old["optimizer"])
            revision = self.curriculum["revision"] + 1
            self.curriculum, self.config = {**old["curriculum"], "revision": revision, "focus_node_ids": [old["curriculum"]["tree"]["node_id"]]}, old["config"]
            self.use_config()
            self.rounds.set_curriculum(self.curriculum, self.config)
            self.focus_index = 0
            self.begin_focus()
        self.incumbent = None
        verdict = {"verdict": "revision_kept" if kept else "old_agent_restored", "agent_before_from_frame": old["frames"], "before": old_result, "after": new_result, "revision": self.curriculum["revision"]}
        self.comparisons.append({"frames": self.frames, **verdict})
        self.emit("comparison", **verdict)
        self.save("latest")
        self.manifest()

    # ---- Reviews
    def context(self):
        return self.curriculum["revision"], self.focus_index

    def evidence(self):
        return {"frames": self.frames, "remaining_frames": self.total - self.frames, "hours_so_far": round((time.monotonic() - self.began) / 3600, 2), "development_evaluations": self.history[-6:],
                "training_since_the_last_change": self.rounds.statistics(), "focus": {"queue": self.curriculum["focus_node_ids"], "now": self.focus, "since_frame": self.focus_start, "rounds": self.rounds.focus_rounds, "successes": self.rounds.focus_successes},
                "comparisons": self.comparisons[-4:], "comparison_open": self.incumbent is not None, "previous_decisions": self.decisions[-3:],
                "exploration_standard_deviations": dict(zip(self.rounds.tree.index.leaf_order, self.model.policy.log_std.detach().exp().mean(1).cpu().numpy().round(3).tolist())),
                "review_schedule": {"calls_used": self.calls, "call_cap": self.args.max_calls, "minimum_review_after_frames": int(.0375 * self.total), "default_review_after_frames": self.total // 16,
                                    "maximum_review_after_frames": self.total // 8, "last_call_start_frame": self.total * 7 // 8, "total_frames": self.total}}

    def review(self):
        if self.pool is None or self.future is not None or self.calls >= self.args.max_calls or not self.next_review <= self.frames <= self.total * 7 // 8:
            return
        if not self.history:
            self.development()
        self.calls += 1
        self.asked_context, self.asked_frame = self.context(), self.frames
        self.future = self.pool.submit(self.ask, deepcopy(self.curriculum), dict(self.config), self.evidence(), self.memory, self.rounds.metric_names, self.facts, self.rules,
                                       self.output / "planner" / f"call_{self.calls:02d}", model=self.args.model, reasoning_effort=self.args.reasoning_effort)
        self.emit("planner_started", call=self.calls, revision=self.curriculum["revision"])

    def use_config(self):
        model, c = self.model, self.config
        model.gamma = model.rollout_buffer.gamma = c["gamma"]
        model.gae_lambda = model.rollout_buffer.gae_lambda = c["gae_lambda"]
        model.ent_coef, model.learning_rate, model.lr_schedule = c["entropy_coef"], c["learning_rate"], lambda _: c["learning_rate"]

    def apply_ready(self):
        if self.future is None or not self.future.done():
            return
        future, self.future = self.future, None
        interval = self.total // 16
        try:
            decision = future.result()
            if self.asked_context != self.context():
                raise ValueError("the curriculum or the focus has changed since the question")
            curriculum, sources, changes = apply_decision(self.curriculum, decision, self.rounds.metric_names)
            if decision["action"] == "revise_curriculum":
                if self.incumbent is None and not same_structure(curriculum, self.curriculum):
                    self.incumbent = self.capture()
                self.model.policy.remap_heads(sources)
                self.curriculum, self.config = curriculum, {**self.config, **changes}
                self.use_config()
                self.rounds.set_curriculum(self.curriculum, self.config)
                self.focus_index = 0
                self.begin_focus()
                self.save(f"revision_{curriculum['revision']}")
            self.memory = decision["memory"]
            interval = min(self.total // 8, max(int(.0375 * self.total), decision.get("review_after_frames", interval)))
            self.decisions.append(self.emit("planner_applied", call=self.calls, evidence_frame=self.asked_frame, action=decision["action"], reason=decision["reason"], decision=decision, revision=self.curriculum["revision"]))
        except Exception as error:
            self.decisions.append(self.emit("planner_not_applied", call=self.calls, evidence_frame=self.asked_frame, error=f"{type(error).__name__}: {error}"[:1000]))
        self.next_review = self.frames + interval
        if self.calls < self.args.max_calls and self.frames < self.total * 7 // 8 < self.next_review:  # As published: one last review where it still helps
            self.next_review = max(self.frames + int(.0375 * self.total), self.total * 7 // 8 - self.rounds.num_envs * self.model.n_steps)
        self.manifest()

    def finish(self):
        """An open comparison is settled, and the last agent is evaluated and saved. best is the one with the highest success in all evaluations."""
        self.compare(now=True)
        result = self.development()
        self.save("last", development=result)
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
            if self.future is not None:
                self.emit("planner_reply_unused_at_the_end", call=self.calls)
        self.emit("finished", reason=self.stop or "learner ended", best_development_success=self.best, best_frame=self.best_frame)
        self.manifest("complete")
