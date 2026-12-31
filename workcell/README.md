# CoGrow for a robot workcell

This adapter runs CoGrow on a robot workcell whose simulator has many scenes at once on the GPU. The planner and the controllers evolve together, as in the paper: PPO trains a small controller for each skill, and a language model reviews the measurements and keeps the skill tree, splits a skill in sequence or gives it a conditional branch.

The authors wrote an interface for each of their tasks: the measures of progress, what the controllers see, and how their outputs move the robot. Here you write it for your task, in one Python file. The planner can change everything that is built on it, but not the interface itself.

## Order of work
Run everything from the root of the repository. `python` is `workcell/.venv/bin/python`.
```
python -m workcell new my_task/interface.py              # an empty interface, with an explanation of every part
python -m workcell check my_task/interface.py            # tries it out with random actions: shapes, ranges, saved states, speed
python -m workcell train my_task/interface.py --output runs/first --total-frames 20000000
python -m workcell evaluate runs/first/best              # fresh rounds, on other random numbers with --seed
python -m workcell export runs/first/best --to somewhere/policy     # a folder with policy.py, which needs only PyTorch and NumPy
```
`--help` after a command lists its options. The first start in a new home folder compiles the simulation, which takes one to several minutes. `check` measures how fast the scenes run: try it with different `--scenes`, because the best number depends on the task and the graphics card.

## Words
- **Round:** one pass through the skill tree, from its beginning to the success that your interface measures. After it, the next round begins in the same scene. So a policy repeats rounds until its time is over, and you decide what one round is.
- **Transition, frame:** one output of a controller in one scene. It holds for `STEPS` control steps.
- **Skill:** a leaf of the tree. It has its own controller head, rewards, and a condition that says when it is complete.
- **Focus:** the part of the tree that is trained now. The root is always the last one.
- **Entry state:** a saved scene at the moment when a skill was entered. While a later skill is in focus, most rounds begin in such states.

## The interface
| Part | What it is |
| --- | --- |
| `METRICS` | Name and meaning of each measure of progress, from 0 to 1. Rewards, conditions and branches can use only these |
| `FEATURES`, `ACTIONS` | A name for every number that a controller sees and puts out |
| `STEPS`, `ROUND_SECONDS` | How long one output holds, and after what time a round has failed |
| `ROUNDS` | After so many successful rounds in a row, a training scene starts again. `None`: never because of that |
| `PRIOR` | The metric weights of the first skill. `None`: all the same |
| `FACTS` | What else the planner should know about the task. It also gets the source of the interface |
| `reset`, `begin` | A scene has started, a round begins |
| `look` | Features, metrics, success and failure now |
| `act` | Turns the last output of the controller into a command for the robot, at every control step |

All tensors have one row per scene. The final policy uses the same class with one scene on the CPU, so take the device and the number of scenes from the arguments. What a scene has to remember must be a tensor with one row per scene, made in `__init__` as an attribute of `self`. Then it is saved and restored with the scene. `look` must not change it. If the simulator for training has other numbers of objects than the scene in which the policy will act, the arrays in `obs` have other lengths there, and the interface must work with both.

## What happens in training
Every run begins with one skill for the whole round. `--total-frames` is the budget, and evaluations and comparisons use it up too.

| What | When |
| --- | --- |
| Update of the controllers | Every 64 transitions of all scenes. 8 minibatches, 4 epochs |
| Next focus | After 30% success in at least 64 rounds that reached it, or 1/8 of the budget |
| Evaluation on fresh starts | At every 1/16 of the budget, or less often if rounds are long. The best agent so far is in `best/` |
| Reviews by the planner | The first after 1/16 of the budget, then when the planner asks for the next, 3.75% to 12.5% of the budget later. At most 12, and none in the last 1/8. Training goes on meanwhile |
| Comparison after a change of the tree | When the root has been in focus for 1/32 of the budget. Both agents play the same fresh starts. If the new one is worse, the old one comes back |

A run folder has `events.jsonl` (everything that happened), `manifest.json` (the state now), `planner/call_*/` (question and answer of each review), the agents `best/`, `latest/`, `last/` and `revision_*/`, `sb3/progress.csv` (the numbers of PPO), and the recordings. `--start-from <agent>` goes on from a saved agent in a new run, if metrics, features and actions are the same. SIGTERM or `--minutes` ends a run early, and the last agent is still evaluated and saved.

## Recordings
A training run records a few rounds, so that one can see what the numbers mean:

| Which rounds | How many |
| --- | --- |
| Of each evaluation, the first round from the same starts every time | 4, or `--episodes N`. 0 records nothing at all |
| Of the training after it, rounds that reached the skill in focus and did not complete it | At most 2 |
| Of a saved agent, when you ask: `python -m workcell evaluate runs/first/best --record 8` | 8. They are added to the run that the agent is from |

`episodes.jsonl` has a line for each: when, how it ended, in which skill, and the reward. `episodes/<name>/record.npz` has the positions of everything 10 times a second (`scene_time`, `qpos`, with the names in `joints`), and for every transition the skill that acted, the reward and the measures (`step_time`, `skill`, `reward`, `metrics`). `episodes.py` describes all of it. Recording does not change the training.

## Connecting a simulator
`simulation.py` says what it needs: a module with `make(scenes, seed)`. The default is the module `scenes` on the Python path, `--simulation` names another module or file. The state of a scene is found by itself: every tensor with one row per scene. Recordings have positions if there is `sim.qpos`, and what the optional `record(env, which)` adds.

The planner is called through the `claude` command, see `cogrow_core/planning/claude.py`. It has no tools and sees only the evidence of the run.

## What differs from the published environments
- The tree with branches and up to 21 skills is that of Craftax. The PPO network, the reward and the entry states are those of RoboCasa, for many scenes at once.
- PPO has the published settings. The numbers of steps, minibatches and epochs are those of Craftax, which also has about 1,000 environments.
- Rounds follow each other in a scene. In the published tasks an episode ends with its first success.
- The comparison after a change of the tree follows appendix C.5 of the paper. The published robot code for single tasks does not have it.

`tests/test_workcell.py` checks all of this on a small made-up workcell without a GPU.
