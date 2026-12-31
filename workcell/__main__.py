"""CoGrow for a workcell with a simulator of many scenes. Run it from the root of the repository: python -m workcell <command> --help

new       writes an empty interface of a task
check     tries an interface out: shapes, ranges, saved states and speed
train     trains the controllers while the planner changes the skill tree
evaluate  plays fresh rounds with a saved agent
export    writes a saved agent as a policy that runs without CoGrow
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import signal
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def build(a, interface_path, curriculum=None, config=None, fresh=2):
    from workcell import interface, simulation
    from workcell.curriculum import CONFIG, initial_curriculum
    from workcell.environment import Rounds
    cls = interface.load(interface_path)
    scenes = simulation.Scenes(simulation.load(a.simulation), cls, a.scenes, a.seed)
    curriculum = curriculum or initial_curriculum(list(cls.METRICS), cls.PRIOR)
    return Rounds(scenes, curriculum, config or CONFIG, a.seed, fresh)


def learner(a, rounds):
    """PPO with the settings of CoGrow's Craftax runs, which also have about a thousand environments: 64 steps, 8 minibatches, 4 epochs."""
    from stable_baselines3 import PPO
    from workcell.policy import TreePolicy
    c = rounds.config
    return PPO(TreePolicy, rounds, learning_rate=c["learning_rate"], n_steps=a.rollout, batch_size=max(2, rounds.num_envs * a.rollout // 8), n_epochs=4, gamma=c["gamma"], gae_lambda=c["gae_lambda"],
               clip_range=.2, ent_coef=c["entropy_coef"], vf_coef=.5, max_grad_norm=1., seed=a.seed, device=rounds.device, policy_kwargs=dict(log_std_init=-.5), verbose=0)


def read_agent(folder):
    folder = Path(folder)
    if not (folder / "agent.json").exists():
        sys.exit(f"{folder} is no saved agent. A training run has some, such as best/ and last/")
    return json.loads((folder / "agent.json").read_text())


def load_weights(policy, folder, optimizer=True):
    saved = torch.load(Path(folder) / "policy.pt", map_location=policy.device, weights_only=True)
    policy.load_state_dict(saved["policy"])
    if optimizer:
        policy.optimizer.load_state_dict(saved["optimizer"])


def new(a):
    if a.file.exists():
        sys.exit(f"{a.file} exists already")
    a.file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "template.py", a.file)
    print(f"wrote {a.file}. README.md in {HERE} explains it")


@torch.no_grad()
def check(a):
    start = time.perf_counter()
    rounds = build(a, a.interface, fresh=1)
    scenes, W = rounds.scenes, rounds.num_envs
    print(f"{W} scenes, built in {time.perf_counter() - start:.0f} s. {len(scenes.paths)} tensors belong to a scene, {scenes.memory() / 1e3:.0f} kB for each. A round has at most {rounds.horizon} transitions of {scenes.interface.STEPS * scenes.env.dt:g} s")
    wrong = []
    rounds.reset()
    before = [v.clone() for v in scenes.save(slice(None))]
    first = rounds.look(rounds.obs)
    if any(not torch.equal(x, y) for x, y in zip(before, scenes.save(slice(None)))):
        wrong.append("look changes what a scene remembers. Only reset, begin and act may do that")
    if first[2].any():
        wrong.append(f"success is true at the beginning of a round in {int(first[2].sum())} of {W} scenes")
    if first[3].any():
        wrong.append(f"failure is true at the beginning of a round in {int(first[3].sum())} of {W} scenes")
    actions = [torch.rand(W, len(scenes.interface.ACTIONS), device=rounds.device) * 2 - 1 for _ in range(a.steps)]
    everyone, seen, largest = torch.arange(W, device=rounds.device), [], None
    torch.cuda.synchronize() if rounds.device.type == "cuda" else None
    begin = time.perf_counter()
    for action in actions:
        r = rounds.advance(action)
        seen.append((rounds.features, rounds.metrics))
        rounds.go_on(r["terminated"] | r["truncated"], r["success"])
        largest = {k: v + int(r[k].sum()) for k, v in (largest or {"success": 0, "failure": 0, "truncated": 0}).items()}
    torch.cuda.synchronize() if rounds.device.type == "cuda" else None
    speed = W * a.steps / (time.perf_counter() - begin)
    print(f"{speed:,.0f} transitions per second with random actions, so {speed * 3600 / 1e6:.1f} million in an hour without the learner. Rounds that ended meanwhile: {largest}")
    for kind, names, i in (("feature", scenes.interface.FEATURES, 0), ("metric", rounds.metric_names, 1)):
        x = torch.cat([s[i] for s in seen])
        for name, low, mean, high in zip(names, x.amin(0).tolist(), x.mean(0).tolist(), x.amax(0).tolist()):
            print(f"  {kind:8}{name:40} from {low:9.3f} to {high:9.3f}, mean {mean:9.3f}")
        if i == 0 and x.abs().max() > 10:
            wrong.append("some features are larger than 10. Scale them, or the controllers cannot use them")
    # A saved state must go on as the scene itself did
    saved = scenes.save(everyone)
    rounds.obs = scenes.observe()
    ends = []
    for _ in range(2):
        scenes.restore(everyone, saved)
        obs = scenes.observe()
        for action in actions[:3]:
            obs, _ = scenes.step(action, obs)
        ends.append(rounds.look(obs)[0])
    apart = (ends[0] - ends[1]).abs().amax(1)
    print(f"the same actions from the same saved state twice: features differ by {apart.median().item():.2g} in the middle scene, {apart.quantile(.95).item():.2g} in the worst 5%")
    if apart.median() > .1:
        wrong.append("a restored scene does not go on as before. Does the interface keep something that is not a tensor with one row per scene, made in __init__?")
    print("\n".join(["", "PROBLEMS:", *(f"- {w}" for w in wrong)]) if wrong else "\nno problem found")
    sys.exit(bool(wrong))


def train(a):
    from stable_baselines3.common.logger import configure
    from workcell.control import Control, write
    from workcell.curriculum import CONFIG
    if a.output.exists():
        sys.exit(f"{a.output} exists already")
    before = read_agent(a.start_from) if a.start_from else None
    config = {**CONFIG, **(before["config"] if before else {})}
    curriculum = {**before["curriculum"], "focus_node_ids": [before["curriculum"]["tree"]["node_id"]]} if before else None
    rounds = build(a, a.interface, curriculum, config)
    if before:
        same = {"metrics": rounds.metric_names, "features": list(rounds.interface.FEATURES), "actions": list(rounds.interface.ACTIONS)}
        if different := [k for k, v in same.items() if before[k] != v]:
            sys.exit(f"the saved agent had other {' and '.join(different)}")
    model = learner(a, rounds)
    if before:
        load_weights(model.policy, a.start_from)
    a.output.mkdir(parents=True)
    write(a.output / "settings.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != "do"} | {"ppo_batch_size": model.batch_size, "ppo_epochs": model.n_epochs, "transitions_in_a_round_at_most": rounds.horizon})
    control = Control(a, rounds, rounds.curriculum, config)
    signal.signal(signal.SIGTERM, lambda *_: setattr(control, "stop", "terminated"))
    model.set_logger(configure(str(a.output / "sb3"), ["csv"]))
    try:
        model.learn(a.total_frames, callback=control)
    except KeyboardInterrupt:
        control.stop = "interrupted"
    control.finish()


@torch.no_grad()
def evaluate(a):
    agent, run = read_agent(a.agent), a.agent.resolve().parent
    if a.record and not (run / "events.jsonl").exists():
        sys.exit(f"--record adds to the recordings of the training run that the agent is from, but {run} is none")
    rounds = build(a, a.agent / "interface.py", agent["curriculum"], agent["config"], fresh=1)
    a.rollout = 2
    policy = learner(a, rounds).policy
    load_weights(policy, a.agent, optimizer=False)
    rounds.reset()
    random = torch.Generator(rounds.device).manual_seed(a.seed)
    film = None
    if a.record:
        from workcell.episodes import Film
        which = range(min(a.record, rounds.num_envs))
        film = Film(rounds, run, "asked", list(which), len(which), frames=agent["frames"], revision=agent["curriculum"]["revision"], focus=agent["curriculum"]["tree"]["node_id"], agent=a.agent.name, seed=a.seed)
    result = rounds.evaluate(lambda x, phase: policy.act(x, phase, random, a.deterministic), agent["curriculum"], a.rounds, film=film)
    print(json.dumps(result, indent=1))
    if a.output:
        a.output.write_text(json.dumps(result, indent=1) + "\n")


def export(a):
    agent = read_agent(a.agent)
    if a.to.exists() and any(a.to.iterdir()):
        sys.exit(f"{a.to} is not empty. Move what is in it out of the way first, or export to a new folder")
    a.to.mkdir(parents=True, exist_ok=True)
    weights = torch.load(a.agent / "policy.pt", map_location="cpu", weights_only=True)["policy"]
    leaves = len(agent["curriculum"]["skills"])
    net = {"shared_weight": weights["actor_shared.0.weight"], "shared_bias": weights["actor_shared.0.bias"], "log_std": weights["log_std"][:leaves]}
    for i in range(3):
        net |= {f"weight_{i}": weights[f"actor_heads.{i}.weight"][:leaves], f"bias_{i}": weights[f"actor_heads.{i}.bias"][:leaves]}
    np.savez(a.to / "heads.npz", **{k: v.numpy() for k, v in net.items()})
    (a.to / "agent.json").write_text(json.dumps({**agent, "deterministic": a.deterministic, "seed": a.seed}, indent=1) + "\n")
    shutil.copyfile(HERE / "runtime.py", a.to / "policy.py")
    shutil.copyfile(HERE / "tree.py", a.to / "tree.py")
    for file in a.agent.rglob("*"):
        if file.is_file() and file.name not in ("policy.pt", "agent.json") and "__pycache__" not in file.parts:
            (a.to / file.relative_to(a.agent)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, a.to / file.relative_to(a.agent))
    print(f"wrote {a.to}: {leaves} skills, {'mean actions' if a.deterministic else 'actions drawn as in training'}")


def main():
    p = argparse.ArgumentParser(prog="python -m workcell", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)

    def command(name, do, text):
        c = commands.add_parser(name, help=text, description=text, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        c.set_defaults(do=do)
        return c

    def simulator(c, scenes):
        c.add_argument("--simulation", default="scenes", help="module or file with make(scenes, seed), see simulation.py")
        c.add_argument("--scenes", type=int, default=scenes, help="scenes at once")
        c.add_argument("--seed", type=int, default=0)

    c = command("new", new, "Write an empty interface.")
    c.add_argument("file", type=Path)
    c = command("check", check, "Try an interface out with random actions.")
    c.add_argument("interface", type=Path)
    simulator(c, 256)
    c.add_argument("--steps", type=int, default=30, help="transitions of every scene")
    c = command("train", train, "Train, with reviews by the planner. Prints one line of JSON for each event. SIGTERM ends it in good order.")
    c.add_argument("interface", type=Path)
    c.add_argument("--output", type=Path, required=True, help="new folder for the run")
    c.add_argument("--total-frames", type=int, required=True, help="the budget in transitions. Focus, reviews and evaluations are planned as shares of it")
    c.add_argument("--minutes", type=float, help="stop after this time, also if the budget is not used up")
    simulator(c, 1024)
    c.add_argument("--start-from", type=Path, help="a saved agent with the same metrics, features and actions, to go on from")
    c.add_argument("--rollout", type=int, default=64, help="transitions of every scene between two updates")
    c.add_argument("--eval-rounds", type=int, default=2, help="rounds that every scene plays, one after the other, in an evaluation")
    c.add_argument("--episodes", type=int, default=4, help="starts whose first round is recorded at every evaluation, and scenes in which rounds of training that did not succeed are looked for. 0: no recordings")
    c.add_argument("--max-calls", type=int, default=12, choices=range(13), metavar="0-12", help="reviews by the planner. 0: the tree stays as it is")
    c.add_argument("--model", default="claude-opus-5-6")
    c.add_argument("--reasoning-effort", default="high")
    c = command("evaluate", evaluate, "Play fresh rounds with a saved agent.")
    c.add_argument("agent", type=Path)
    simulator(c, 1024)
    c.add_argument("--rounds", type=int, default=2)
    c.add_argument("--record", type=int, default=0, metavar="N", help="also record the first round of so many scenes, in episodes/ of the training run")
    c.add_argument("--deterministic", action="store_true", help="mean actions instead of drawn ones")
    c.add_argument("--output", type=Path)
    c = command("export", export, "Write a saved agent as a policy: a folder with policy.py.")
    c.add_argument("agent", type=Path)
    c.add_argument("--to", type=Path, required=True)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--deterministic", action="store_true", help="mean actions instead of drawn ones")
    a = p.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
