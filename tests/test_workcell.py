"""Check the workcell adapter on a made-up workcell, on the CPU and without a language model."""
from importlib.util import find_spec
from copy import deepcopy
import argparse
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

READY = all(find_spec(n) for n in ("torch", "stable_baselines3"))
if READY:
    import numpy as np
    import torch
    from cogrow_core.planning import claude
    from workcell import __main__ as cli, planner
    from workcell.control import Control
    from workcell.curriculum import CONFIG, apply_decision, initial_curriculum, same_structure, validate_curriculum
    from workcell.episodes import Film
    from workcell.simulation import load
    from workcell.tree import TreeRuntime

ROOT = Path(__file__).resolve().parents[1]
TOY = Path(__file__).resolve().parent / "workcell_toy"
METRICS = ["near_object", "held", "near_target"]
SUCCESS = {"type": "native_success"}


def leaf(name):
    return {"type": "phase", "node_id": f"n_{name}", "phase": name}


def skill(name, condition=None, **reward):
    return {"name": name, "success_condition": condition or SUCCESS, "reward": {"native": 1.0, "phase_bonus": 0.0, **reward}}


def at_least(metric, threshold):
    return {"type": "metric_at_least", "metric": metric, "threshold": threshold}


def two_skills(**more):
    return {"action": "revise_curriculum", "reason": "r", "memory": "m", "tree": {"type": "seqand", "node_id": "all", "children": [leaf("fetch"), leaf("bring")]},
            "skills": [skill("fetch", at_least("held", 1), near_object=1.0, phase_bonus=1.0), skill("bring", near_target=1.0)],
            "head_sources": {"fetch": "whole_round", "bring": "whole_round"}, "focus_node_ids": ["n_bring", "all"], "config_changes": {"entropy_coef": 0.0}, **more}


def options(folder, **more):
    return argparse.Namespace(**{"interface": TOY / "interface.py", "simulation": str(TOY / "scenes.py"), "scenes": 64, "seed": 0, "rollout": 16, "output": Path(folder) / "run", "total_frames": 40_000, "minutes": None,
                                 "start_from": None, "eval_rounds": 2, "episodes": 4, "max_calls": 0, "model": "none", "reasoning_effort": "high", **more})


@unittest.skipUnless(READY, "needs PyTorch and Stable-Baselines3")
class WorkcellTest(unittest.TestCase):
    def rounds(self, curriculum=None, **more):
        torch.manual_seed(0)
        return cli.build(options("/tmp", **more), TOY / "interface.py", curriculum)

    # ---- Tree
    def test_a_tree_with_a_branch_runs_the_child_that_the_selector_names(self):
        tree = {"type": "seqand", "node_id": "all", "children": [leaf("a"), {"type": "xor", "node_id": "way", "selector": at_least("held", .5), "children": [leaf("b"), leaf("c")]}, leaf("d")]}
        curriculum = {"revision": 0, "tree": tree, "focus_node_ids": ["all"], "skills": [skill("a", at_least("near_object", .5)), skill("b", at_least("near_target", .5)), skill("c", at_least("near_target", .9)), skill("d")]}
        validate_curriculum(curriculum, METRICS)
        run, no = TreeRuntime(curriculum, METRICS), torch.zeros(3, dtype=torch.bool)
        metrics = torch.tensor([[.6, 1, 0], [.6, 0, 0], [.1, 1, 0]])
        phase, done = run.advance(torch.zeros(3, dtype=torch.long), metrics, no)
        self.assertEqual(phase.tolist(), [1, 2, 0])  # b, c, and still a
        self.assertEqual(done[:, 0].tolist(), [True, True, False])
        phase, _ = run.advance(phase, torch.tensor([[0, 0, .6], [0, 0, .6], [.6, 1, .6]]), no)
        self.assertEqual(phase.tolist(), [3, 2, 3])  # The third went through a and b at once
        phase, _ = run.advance(phase, metrics, ~no)
        self.assertEqual(phase[0].item(), 4)
        self.assertEqual(run.index.span("way"), (1, 2))

    def test_wrong_decisions_are_refused(self):
        start = initial_curriculum(METRICS)
        new, sources, changes = apply_decision(start, two_skills(), METRICS)
        self.assertEqual((sources, changes, new["revision"]), ([0, 0], {"entropy_coef": 0.0}, 1))
        self.assertFalse(same_structure(start, new))
        wrong = [{"action": "stop", "reason": "", "memory": ""}, two_skills(extra=1), two_skills(head_sources={"fetch": "whole_round"}), two_skills(config_changes={"gamma": 1.0}), two_skills(focus_node_ids=["nowhere"]),
                 two_skills(skills=[skill("fetch", at_least("held", 1), near_object=.8, held=.3), skill("bring")]), two_skills(skills=[skill("fetch", at_least("unknown", 1)), skill("bring")]),
                 two_skills(skills=[skill("fetch", at_least("held", 1)), skill("bring", at_least("held", 1))])]  # The last skill must end with the real success
        for decision in wrong:
            with self.subTest(decision=decision), self.assertRaises(ValueError):
                apply_decision(start, decision, METRICS)
        self.assertEqual(apply_decision(start, two_skills(focus_node_ids=["n_fetch"]), METRICS)[0]["focus_node_ids"], ["n_fetch", "all"])

    # ---- Scenes
    def test_a_restored_scene_goes_on_as_before(self):
        rounds = self.rounds()
        rounds.reset()
        self.assertNotIn(("env", "table"), rounds.scenes.paths)
        self.assertIn(("env", "counts", "delivered"), rounds.scenes.paths)
        self.assertIn(("interface", "delivered"), rounds.scenes.paths)
        some, saved = torch.tensor([3, 5]), rounds.scenes.save(torch.tensor([10, 11]))
        rounds.scenes.restore(some, saved)
        obs, _ = rounds.scenes.step(torch.ones(64, 2), rounds.scenes.observe())
        for name in ("at", "object", "held"):
            self.assertTrue(torch.equal(obs[name][some], obs[name][torch.tensor([10, 11])]), name)

    def test_rewards_focus_and_replay(self):
        curriculum, _, _ = apply_decision(initial_curriculum(METRICS), two_skills(), METRICS)
        rounds = self.rounds(curriculum)
        rounds.reset()
        env = rounds.scenes.env
        towards = lambda: torch.where(env.held[:, None], env.target, env.object) - env.at
        for _ in range(30):
            before, phase = rounds.metrics.clone(), rounds.phase.clone()
            _, reward, done, infos = (rounds.step_async((towards() * 10).clamp(-1, 1).numpy()), rounds.step_wait())[1]
        self.assertGreater(int(rounds.completions[0]), 64)
        self.assertGreater(int(rounds.ended["fresh"]["succeeded"].sum()), 64)  # The scenes went on to the next round
        self.assertGreater(rounds.entries[1].size, 32)
        rounds.set_focus("n_bring")
        state = rounds.reset()
        self.assertGreater(rounds.replayed.float().mean().item(), .7)
        self.assertTrue((state["phase_id"][rounds.replayed.numpy()] == 1).all() and env.held[rounds.replayed].all())
        self.assertGreater(rounds.elapsed[rounds.replayed].min().item(), 0)
        i = int(rounds.replayed.nonzero()[0])  # One transition by hand
        before = rounds.metrics[i, 2].item()
        rounds.step_async(np.zeros((64, 2)))
        _, reward, done, _ = rounds.step_wait()
        self.assertFalse(done[i])
        self.assertAlmostEqual(reward[i], CONFIG["gamma"] * before - before, places=5)

    def test_an_evaluation_does_not_disturb_training_and_repeats(self):
        rounds = self.rounds()
        rounds.reset()
        for _ in range(3):
            rounds.step_async(np.ones((64, 2)) * .3)
            rounds.step_wait()
        kept, phase, metrics = rounds.scenes.save(slice(None)), rounds.phase.clone(), rounds.metrics.clone()
        env, act = rounds.scenes.env, lambda x, p: ((torch.where(x[:, 4:] > 0, x[:, 2:4], x[:, :2])) * 10).clamp(-1, 1)
        a = rounds.evaluate(act, rounds.curriculum)
        self.assertEqual((a["episodes"], a["success_rate"]), (128, 1.0))
        for x, y in zip(kept, rounds.scenes.save(slice(None))):
            self.assertTrue(torch.equal(x, y))
        self.assertTrue(torch.equal(phase, rounds.phase) and torch.equal(metrics, rounds.metrics))
        b = rounds.evaluate(lambda x, p: torch.zeros(64, 2), rounds.curriculum)
        self.assertEqual((b["successes"], b["rounds_that_ran_out_of_time"], b["episodes"]), (0, 128, 128))
        self.assertEqual(rounds.evaluated, a["transitions"] + b["transitions"])

    # ---- The whole loop
    def run_control(self, folder, ask, **more):
        a = options(folder, **{"scenes": 512, **more})
        rounds = self.rounds(scenes=a.scenes)
        model = cli.learner(a, rounds)
        from stable_baselines3.common.logger import configure
        a.output.mkdir()
        model.set_logger(configure(str(a.output / "sb3"), ["csv"]))
        control = Control(a, rounds, rounds.curriculum, dict(CONFIG), ask)
        with contextlib.redirect_stdout(io.StringIO()):
            model.learn(a.total_frames, callback=control)
            control.finish()
        return control, [json.loads(x) for x in (a.output / "events.jsonl").read_text().splitlines()]

    def test_training_with_a_planner_and_a_policy_that_runs_alone(self):
        asked = []

        def ask(curriculum, config, evidence, memory, names, facts, rules, folder, **_):
            asked.append(json.loads(json.dumps([evidence, facts, rules])))
            return two_skills() if len(asked) == 1 else {"action": "keep_training", "reason": "", "memory": "kept"}

        with tempfile.TemporaryDirectory() as folder:
            control, events = self.run_control(folder, ask, max_calls=3, total_frames=400_000)
            kinds = [e["event"] for e in events]
            self.assertIn("planner_applied", kinds)
            self.assertIn("focus_finished", kinds)
            self.assertEqual(kinds.count("comparison"), 1)
            self.assertEqual(events[-1]["event"], "finished")
            self.assertLess(events[-1]["frames"], 400_000 * 1.3)
            self.assertGreater(control.history[-1]["success_rate"], .8, "the toy should be learned")
            self.assertIn("near_target", asked[0][1]["metrics"])
            self.assertIn("class Interface", asked[0][1]["source"])
            # Handed in, it does the same in a process of its own, which has neither CoGrow nor Stable-Baselines3
            out = Path(folder) / "policy"
            with contextlib.redirect_stdout(io.StringIO()):
                cli.export(argparse.Namespace(agent=control.output / "last", to=out, deterministic=True, seed=0))
            self.assertEqual({f.name for f in out.iterdir()}, {"policy.py", "interface.py", "tree.py", "agent.json", "heads.npz"})
            code = """
import sys, numpy as np, torch
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import policy, scenes
_, env = scenes.make(1, 5)
p, obs = policy.Policy(None, {"speed": 2.0, "control_dt": env.dt}), env.reset()
for _ in range(600):
    obs, _ = env.step(torch.as_tensor(p({k: v[0].numpy() for k, v in obs.items()}))[None])
assert not {"stable_baselines3", "workcell", "cogrow_core"} & set(sys.modules)
print("RESULT", p.rounds["succeeded"], sum(p.rounds.values()))
"""
            done = subprocess.run([sys.executable, "-c", code, str(out), str(TOY)], capture_output=True, text=True, cwd=folder)
            self.assertEqual(done.returncode, 0, done.stderr)
            good, played = map(int, done.stdout.split("RESULT")[1].split())
            self.assertGreater(good, .7 * played)
            # The network of the policy is that of the learner
            sys.path.insert(0, str(out))
            try:
                alone = load(str(out / "policy.py")).Policy(None, {"speed": 2.0, "control_dt": .05})
            finally:
                sys.path.remove(str(out))
            x = torch.randn(1, 5)
            for phase in range(2):
                both = alone.decide(x, phase), control.model.policy.act(x, torch.tensor([phase]), deterministic=True)
                self.assertTrue(torch.allclose(*both, atol=1e-5))

    def test_the_commands_as_they_are_typed(self):
        def run(*words):
            done = subprocess.run([sys.executable, "-m", "workcell", *map(str, words)], capture_output=True, text=True, cwd=TOY.parent.parent)
            self.assertEqual(done.returncode, 0, done.stdout[-1500:] + done.stderr[-1500:])
            return done.stdout

        where = ("--simulation", TOY / "scenes.py", "--scenes", 64)
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "first", Path(folder) / "second"
            self.assertIn("no problem found", run("check", TOY / "interface.py", *where))
            train = ("train", TOY / "interface.py", *where, "--total-frames", 16_000, "--max-calls", 0, "--output")
            self.assertIn('"finished"', run(*train, first))
            result = json.loads(run("evaluate", first / "last", *where, "--rounds", 1, "--record", 3))
            self.assertEqual(result["episodes"], 64)
            kept = [json.loads(x) for x in (first / "episodes.jsonl").read_text().splitlines()]
            self.assertEqual([(e["kind"], e["scene"]) for e in kept[-3:]], [("asked", 0), ("asked", 1), ("asked", 2)])
            self.assertTrue(all((first / "episodes" / e["episode"] / "record.npz").exists() for e in kept))
            self.assertIn('"finished"', run(*train, second, "--start-from", first / "last"))
            run("export", second / "last", "--to", Path(folder) / "policy")
            self.assertTrue((Path(folder) / "policy/policy.py").exists())

    def test_recordings_show_what_happened_and_change_nothing(self):
        def play(film_of):
            rounds = self.rounds(apply_decision(initial_curriculum(METRICS), two_skills(), METRICS)[0])
            rounds.scenes.sim.qpos = rounds.scenes.env.at  # The toy has no joints
            torch.manual_seed(0)
            rounds.set_focus("n_bring")
            rounds.scenes.film = film = film_of(rounds)
            rounds.reset()
            out = []
            for _ in range(200):
                rounds.scenes.sim.qpos = rounds.scenes.env.at
                rounds.step_async(torch.rand(rounds.num_envs, 2) * 2 - 1)
                out.append(rounds.step_wait()[1])
            return np.stack(out), film

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            wanted = lambda ended: ended["phase"] == 1 and not ended["success"]
            alone, _ = play(lambda rounds: None)
            seen, film = play(lambda rounds: Film(rounds, folder, "training", [3, 5, 9], 2, tries=50, wanted=wanted, frames=7))
            np.testing.assert_array_equal(alone, seen)
            self.assertTrue(film.over)
            lines = [json.loads(x) for x in (folder / "episodes.jsonl").read_text().splitlines()]
            self.assertEqual(len(lines), 2)
            for line in lines:
                self.assertEqual((line["ended_in"], line["result"], line["frames"]), ("bring", "ran_out_of_time", 7))
                with np.load(folder / "episodes" / line["episode"] / "record.npz") as kept:
                    self.assertAlmostEqual(kept["step_time"][-1], line["seconds"], 5)
                    self.assertAlmostEqual(kept["scene_time"][-1], line["seconds"], 5)
                    self.assertEqual(kept["metrics"].shape, (len(kept["skill"]), 3))
                    self.assertEqual(list(kept["skills"]), ["fetch", "bring"])
                    self.assertAlmostEqual(float(kept["reward"].sum()), line["reward"], 3)

    def test_a_revision_that_makes_it_worse_is_taken_back(self):
        """The new skill can never be completed, so the agent before comes back with its tree, weights and settings."""
        never = two_skills(skills=[skill("fetch", {"type": "all", "conditions": [at_least("held", 1), {"type": "metric_below", "metric": "near_object", "threshold": .1}]}), skill("bring")], config_changes={"learning_rate": .5}, focus_node_ids=["all"])
        with tempfile.TemporaryDirectory() as folder:
            control, events = self.run_control(folder, lambda *_, **__: deepcopy(never), max_calls=1, total_frames=300_000)
            comparison = [e for e in events if e["event"] == "comparison"][0]
            self.assertEqual(comparison["verdict"], "old_agent_restored")
            self.assertEqual([s["name"] for s in control.curriculum["skills"]], ["whole_round"])
            self.assertEqual((control.curriculum["revision"], control.config["learning_rate"], control.model.learning_rate), (2, CONFIG["learning_rate"], CONFIG["learning_rate"]))

    def test_errors_of_the_planner_do_not_stop_training(self):
        def ask(*_, **__):
            raise RuntimeError("no model")
        with tempfile.TemporaryDirectory() as folder:
            control, events = self.run_control(folder, ask, max_calls=2, total_frames=120_000)
            self.assertIn("planner_not_applied", [e["event"] for e in events])
            self.assertEqual(control.curriculum["revision"], 0)

    # ---- Planner
    def test_the_question_holds_the_rules_the_facts_and_the_evidence(self):
        asked = []

        def run(prompt, **_):
            asked.append(prompt)
            return two_skills()

        with tempfile.TemporaryDirectory() as folder:
            facts = {"facts": "FACT", "metrics": {}, "source": "SOURCE"}
            rules = {"graduation": .3, "minimum_rounds": 64, "focus_frames": 1000, "probation": 250, "paired": 128}
            planner.ask(initial_curriculum(METRICS), CONFIG, {"seen": "EVIDENCE"}, "MEMORY", METRICS, facts, rules, Path(folder) / "call", model="m", reasoning_effort="high", run=run)
            for text in ("FACT", "SOURCE", "EVIDENCE", "MEMORY", "whole_round", "same 128 fresh starts"):
                self.assertIn(text, asked[0])
            for name in (*rules, "max_leaves", "max_xor"):
                self.assertNotIn("{" + name + "}", asked[0])

    def test_a_call_through_claude_code(self):
        with tempfile.TemporaryDirectory() as folder:
            fake = Path(folder) / "claude"
            fake.write_text(f"#!{sys.executable}\nimport json, os, sys\nassert not os.listdir('.') and 'CLAUDECODE' not in os.environ\n"
                            "print(json.dumps({'result': '```json\\n' + json.dumps({'args': sys.argv[1:], 'prompt': sys.stdin.read()}) + '\\n```'}))\n")
            fake.chmod(0o755)
            with patch.dict("os.environ", {"PATH": folder, "CLAUDECODE": "1"}):
                answer = claude.run_claude_json("question", output_dir=Path(folder) / "call", model="some-model", reasoning_effort="high")
            self.assertEqual(answer["prompt"], "question")
            self.assertEqual(answer["args"][answer["args"].index("--tools") + 1], "")
            self.assertIn("some-model", answer["args"])
        for text in ("no json", "[1]", '{"a":1} and more'):
            with self.assertRaises(ValueError):
                claude.decode(text)

    def test_the_empty_interface_is_refused_until_it_is_filled_in(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "mine.py"
            with contextlib.redirect_stdout(io.StringIO()):
                cli.new(argparse.Namespace(file=file))
            from workcell import interface
            with self.assertRaises(ValueError):
                interface.load(file)


if __name__ == "__main__":
    unittest.main()
