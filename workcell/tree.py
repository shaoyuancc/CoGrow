"""The skill tree at run time, for many scenes at once: which skill acts, when it is complete, and what follows.

The nodes and routes are those of CoGrow's Craftax controller (craftax/cogrow/craftax/tree.py), here in PyTorch. A tree has
  phase     a leaf: one skill with its own controller head
  seqand    its children, one after the other
  xor       two children, of which one runs: the first if the selector holds at that moment, otherwise the second
Only PyTorch is needed, because export.py copies this file into every policy that is handed in.
"""
from __future__ import annotations

from copy import deepcopy

import torch

MAX_LEAVES, MAX_XOR = 21, 8


class TreeIndex:
    """The nodes of a tree by their ID, and its leaves from left to right."""

    def __init__(self, tree):
        self.nodes, self.parent, self.children, self.leaf_order, self.leaf_node = {}, {}, {}, [], {}
        self._walk(tree, None)
        self.leaf_order = tuple(self.leaf_order)

    def _walk(self, node, parent):
        if not isinstance(node, dict):
            raise ValueError("a tree node must be an object")
        node_id, kind = node.get("node_id"), node.get("type")
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError("every tree node needs a node_id")
        if node_id in self.nodes:
            raise ValueError(f"duplicate node_id: {node_id}")
        allowed = {"phase": {"phase"}, "seqand": {"children"}, "xor": {"children", "selector"}}
        if kind not in allowed:
            raise ValueError(f"unsupported tree node type: {kind}")
        if set(node) != {"type", "node_id"} | allowed[kind]:
            raise ValueError(f"node {node_id} of type {kind} must have exactly node_id, type, {', '.join(sorted(allowed[kind]))}")
        self.nodes[node_id] = node
        if parent is not None:
            self.parent[node_id] = parent
        if kind == "phase":
            if node["phase"] in self.leaf_node:
                raise ValueError(f"duplicate phase leaf: {node['phase']}")
            self.children[node_id] = ()
            self.leaf_order.append(node["phase"])
            self.leaf_node[node["phase"]] = node_id
            return
        if not isinstance(node["children"], list) or not node["children"]:
            raise ValueError(f"empty {kind} node: {node_id}")
        if kind == "xor" and len(node["children"]) != 2:
            raise ValueError("xor nodes require exactly two children")
        for child in node["children"]:
            self._walk(child, node_id)
        self.children[node_id] = tuple(child["node_id"] for child in node["children"])

    def leaves(self, node_id):
        """The names of the leaves below a node. They are next to each other in leaf_order."""
        node = self.nodes[node_id]
        return (node["phase"],) if node["type"] == "phase" else tuple(x for c in self.children[node_id] for x in self.leaves(c))

    def span(self, node_id):
        """The numbers of the first and the last leaf below a node."""
        leaves = self.leaves(node_id)
        return self.leaf_order.index(leaves[0]), self.leaf_order.index(leaves[-1])

    def selectors(self):
        return [name for name, node in self.nodes.items() if node["type"] == "xor"]


def holds(condition, metrics, names, success):
    """Whether a condition holds, for each scene. metrics: scenes x metrics, success: scenes."""
    kind = condition["type"]
    if kind == "native_success":
        return success
    if kind == "metric_at_least":
        return metrics[:, names.index(condition["metric"])] >= condition["threshold"]
    if kind == "metric_below":
        return metrics[:, names.index(condition["metric"])] < condition["threshold"]
    parts = torch.stack([holds(c, metrics, names, success) for c in condition["conditions"]])
    return parts.all(0) if kind == "all" else parts.any(0)


class TreeRuntime:
    """Follows the tree in every scene. A phase is the number of a leaf. A phase as large as the number of leaves means that the tree is complete."""

    def __init__(self, curriculum, metric_names, device="cpu"):
        self.index, self.names, self.device = TreeIndex(curriculum["tree"]), list(metric_names), device
        by_name = {skill["name"]: skill for skill in curriculum["skills"]}
        self.skills = [deepcopy(by_name[name]) for name in self.index.leaf_order]
        self.leaves, xor = len(self.skills), self.index.selectors()
        self.selectors = [self.index.nodes[name]["selector"] for name in xor]
        place, leaf = {name: i for i, name in enumerate(xor)}, {name: i for i, name in enumerate(self.index.leaf_order)}

        def descend(node_id, mask):
            node = self.index.nodes[node_id]
            if node["type"] == "phase":
                return leaf[node["phase"]]
            children = self.index.children[node_id]
            return descend(children[0 if node["type"] == "seqand" or mask >> place[node_id] & 1 else 1], mask)

        def successor(node_id, mask):
            while node_id in self.index.parent:
                parent = self.index.parent[node_id]
                siblings = self.index.children[parent]
                at = siblings.index(node_id) + 1
                if self.index.nodes[parent]["type"] == "seqand" and at < len(siblings):
                    return descend(siblings[at], mask)
                node_id = parent
            return self.leaves

        masks = range(1 << len(xor))
        table = lambda rows: torch.tensor(rows, dtype=torch.long, device=device)
        self.first = table([descend(curriculum["tree"]["node_id"], m) for m in masks])
        self.next = table([[successor(self.index.leaf_node[name], m) for name in self.index.leaf_order] for m in masks])

    def _mask(self, metrics, success):
        mask = torch.zeros(len(metrics), dtype=torch.long, device=metrics.device)
        for i, selector in enumerate(self.selectors):
            mask |= holds(selector, metrics, self.names, success).long() << i
        return mask

    def advance(self, phase, metrics, success):
        """Goes on from every skill whose condition holds, as often as needed. Returns the new phases, and which skills were completed: scenes x leaves."""
        mask, done = self._mask(metrics, success), torch.zeros(len(phase), self.leaves, dtype=torch.bool, device=phase.device)
        complete = torch.stack([holds(s["success_condition"], metrics, self.names, success) for s in self.skills], 1)
        for _ in range(self.leaves):
            at = phase.clamp(max=self.leaves - 1)[:, None]
            now = complete.gather(1, at)[:, 0] & (phase < self.leaves)
            if not now.any():
                break
            done.scatter_(1, at, done.gather(1, at) | now[:, None])
            phase = torch.where(now, self.next[mask, at[:, 0]], phase)
        return phase, done

    def start(self, metrics, success):
        """The skill with which a round begins. Skills that are complete already are passed over."""
        phase, _ = self.advance(self.first[self._mask(metrics, success)], metrics, success)
        return phase.clamp(max=self.leaves - 1)  # A round that begins complete still takes one step
