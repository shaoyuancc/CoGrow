"""The curriculum that the planner may change: tree, skills with local rewards, focus queue and learner settings.

The form of a decision is that of CoGrow's Craftax planner (craftax/cogrow/craftax/tree.py, assets/prompts/craftax/adaptive_review.txt),
and a skill's reward is that of its robot planner (robocasa/cogrow/robotics/planner.py). Nothing here changes a learner.
"""
from __future__ import annotations

from copy import deepcopy
import math

from workcell.tree import MAX_LEAVES, MAX_XOR, TreeIndex

CONFIG = dict(learning_rate=2e-4, gamma=.99, gae_lambda=.8, entropy_coef=.01, dense_reward_scale=1.0, frontier_reset_probability=.9)
BOUNDS = dict(learning_rate=(0, 1), gamma=(0, 1), gae_lambda=(0, 1), entropy_coef=(0, 1), dense_reward_scale=(0, 10), frontier_reset_probability=(0, 1))
CONDITIONS = "native_success, metric_at_least, metric_below, all, any"


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def initial_curriculum(metric_names, weights=None):
    """One skill for the whole round, with the same weight on every metric unless the interface gives others."""
    weights = {name: 1 / len(metric_names) for name in metric_names} if weights is None else dict(weights)
    curriculum = {"revision": 0, "tree": {"type": "phase", "node_id": "root", "phase": "whole_round"}, "focus_node_ids": ["root"],
                  "skills": [{"name": "whole_round", "success_condition": {"type": "native_success"}, "reward": {"native": 1.0, **weights, "phase_bonus": 0.0}}]}
    validate_curriculum(curriculum, metric_names)
    return curriculum


def validate_condition(condition, metric_names, depth=0):
    if not isinstance(condition, dict) or depth > 4:
        raise ValueError("a condition must be an object, nested at most four deep")
    kind = condition.get("type")
    if kind == "native_success" and set(condition) == {"type"}:
        return
    if kind in ("metric_at_least", "metric_below") and set(condition) == {"type", "metric", "threshold"}:
        if condition["metric"] not in metric_names:
            raise ValueError(f"unknown metric in a condition: {condition['metric']}")
        if not _number(condition["threshold"]) or not 0 < condition["threshold"] <= 1:
            raise ValueError("a threshold must be in (0, 1]")
        return
    if kind in ("all", "any") and set(condition) == {"type", "conditions"} and isinstance(condition["conditions"], list) and condition["conditions"]:
        for part in condition["conditions"]:
            validate_condition(part, metric_names, depth + 1)
        return
    raise ValueError(f"a condition must be one of {CONDITIONS}, with exactly its own fields")


def validate_curriculum(curriculum, metric_names):
    index = TreeIndex(curriculum["tree"])
    if not 1 <= len(index.leaf_order) <= MAX_LEAVES:
        raise ValueError(f"a tree has 1 to {MAX_LEAVES} leaves")
    if len(index.selectors()) > MAX_XOR:
        raise ValueError(f"a tree has at most {MAX_XOR} xor nodes")
    for name in index.selectors():
        validate_condition(index.nodes[name]["selector"], metric_names)
    skills = curriculum["skills"]
    if not isinstance(skills, list) or any(not isinstance(s, dict) or set(s) != {"name", "success_condition", "reward"} for s in skills):
        raise ValueError("a skill must contain exactly name, success_condition, reward")
    names = [s["name"] for s in skills]
    if any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError("skill names must be nonempty and unique")
    if set(names) != set(index.leaf_order):
        raise ValueError("tree leaves and skill definitions differ")
    keys = {"native", "phase_bonus", *metric_names}
    for skill in skills:
        validate_condition(skill["success_condition"], metric_names)
        reward = skill["reward"]
        if not isinstance(reward, dict) or not {"native", "phase_bonus"} <= set(reward) or set(reward) - keys:
            raise ValueError("a reward needs native and phase_bonus, and may name metrics of the interface")
        if any(not _number(w) or not 0 <= w <= 1 for w in reward.values()):
            raise ValueError("reward weights and bonus must be finite numbers in [0, 1]")
        if sum(w for k, w in reward.items() if k in metric_names) > 1 + 1e-9:
            raise ValueError("the metric weights of a skill must sum to at most 1")
    # Whatever can end the round must be the success that the interface measures, which no planner can change
    by_name = {s["name"]: s for s in skills}
    for name in _last_leaves(index, curriculum["tree"]["node_id"]):
        if by_name[name]["success_condition"] != {"type": "native_success"}:
            raise ValueError(f"nothing follows the skill {name}, so its condition must be native_success")
    focus = curriculum["focus_node_ids"]
    if not isinstance(focus, list) or not focus or len(set(focus)) != len(focus) or set(focus) - set(index.nodes):
        raise ValueError("focus_node_ids must be different node IDs of the tree")
    if focus[-1] != curriculum["tree"]["node_id"]:
        raise ValueError("the last focus must be the root of the tree")


def _last_leaves(index, node_id):
    node, children = index.nodes[node_id], index.children[node_id]
    if node["type"] == "phase":
        return [node["phase"]]
    return [x for c in (children if node["type"] == "xor" else children[-1:]) for x in _last_leaves(index, c)]


def validate_controls(changes):
    if not isinstance(changes, dict) or set(changes) - set(BOUNDS):
        raise ValueError(f"config_changes may only have {', '.join(BOUNDS)}")
    for key, value in changes.items():
        low, high = BOUNDS[key]
        if not _number(value) or not low <= value <= high or key in ("learning_rate", "gamma") and not low < value < high:
            raise ValueError(f"{key} is outside its bounds")


def apply_decision(curriculum, decision, metric_names):
    """Checks a decision. Returns the new curriculum, the old head for every new leaf, and the changed settings."""
    if not isinstance(decision, dict):
        raise ValueError("a decision must be an object")
    required, optional = {"action", "reason", "memory"}, {"experiment", "review_after_frames"}
    if decision.get("action") == "revise_curriculum":
        required |= {"tree", "skills", "head_sources", "focus_node_ids", "config_changes"}
    elif decision.get("action") != "keep_training":
        raise ValueError("only keep_training or revise_curriculum is supported")
    if not required <= set(decision) or set(decision) - required - optional:
        raise ValueError(f"wrong fields: missing {sorted(required - set(decision))}, unknown {sorted(set(decision) - required - optional)}")
    if any(not isinstance(decision[k], str) for k in ("reason", "memory")):
        raise ValueError("reason and memory must be strings")
    if "experiment" in decision:
        e = decision["experiment"]
        if not isinstance(e, dict) or set(e) != {"hypothesis", "evidence", "predicted_effect", "failure_signal"} or any(not isinstance(v, str) for v in e.values()):
            raise ValueError("experiment requires the strings hypothesis, evidence, predicted_effect, failure_signal")
    if "review_after_frames" in decision and (type(decision["review_after_frames"]) is not int or decision["review_after_frames"] <= 0):
        raise ValueError("review_after_frames must be a positive integer")
    old = TreeIndex(curriculum["tree"]).leaf_order
    if decision["action"] == "keep_training":
        return deepcopy(curriculum), list(range(len(old))), {}
    updated = {"revision": curriculum["revision"] + 1, "tree": deepcopy(decision["tree"]), "skills": deepcopy(decision["skills"]), "focus_node_ids": list(decision["focus_node_ids"])}
    root = TreeIndex(updated["tree"]).nodes and updated["tree"]["node_id"]
    if not updated["focus_node_ids"] or updated["focus_node_ids"][-1] != root:  # As in Craftax: the whole round is always trained last
        updated["focus_node_ids"] = [x for x in updated["focus_node_ids"] if x != root] + [root]
    validate_curriculum(updated, metric_names)
    new, sources = TreeIndex(updated["tree"]).leaf_order, decision["head_sources"]
    updated["skills"] = [next(s for s in updated["skills"] if s["name"] == name) for name in new]
    if not isinstance(sources, dict) or set(sources) != set(new) or set(sources.values()) - set(old):
        raise ValueError("head_sources must give an existing leaf for every new leaf")
    validate_controls(decision["config_changes"])
    return updated, [old.index(sources[name]) for name in new], deepcopy(decision["config_changes"])


def same_structure(a, b):
    """Whether only rewards, focus or settings differ, but not the skills, their conditions and their order."""
    conditions = lambda c: {s["name"]: s["success_condition"] for s in c["skills"]}
    return a["tree"] == b["tree"] and conditions(a) == conditions(b)
