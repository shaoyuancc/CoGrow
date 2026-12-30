"""One question to the planner: what it is told, and the check of its answer. The rules are in assets/prompts/workcell/planner.txt."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from cogrow_core.planning.claude import run_claude_json
from cogrow_core.planning.prompts import read_prompt
from workcell.curriculum import apply_decision
from workcell.tree import MAX_LEAVES, MAX_XOR


def contract(rules):
    text = read_prompt("workcell/planner.txt")
    for key, value in {**rules, "max_leaves": MAX_LEAVES, "max_xor": MAX_XOR}.items():
        text = text.replace("{" + key + "}", f"{value:,}" if isinstance(value, int) else str(value))
    return text


def facts(interface, control_dt, horizon):
    """What the interface of the task says about itself."""
    source = Path(interface.SOURCE).read_text(encoding="utf-8") if getattr(interface, "SOURCE", None) else ""
    return {"facts": interface.FACTS.strip(), "metrics": dict(interface.METRICS), "observed_numbers": list(interface.FEATURES), "actions": list(interface.ACTIONS),
            "seconds_per_transition": round(interface.STEPS * control_dt, 6), "transitions_in_a_round_at_most": horizon, "source": source}


def ask(curriculum, config, evidence, memory, metric_names, interface_facts, rules, output_dir, *, model, reasoning_effort, timeout_seconds=1800, run=run_claude_json):
    """Makes one call and checks the answer. A wrong answer raises ValueError and changes nothing."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    known = {k: v for k, v in interface_facts.items() if k != "source"}
    dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, allow_nan=False)
    prompt = "\n\n".join([contract(rules), "INTERFACE FACTS:\n" + dump(known), "SOURCE OF THE INTERFACE (what is measured, and how actions move the robot; it cannot be changed):\n" + interface_facts["source"],
                          "CURRENT CURRICULUM:\n" + dump(curriculum), "CURRENT SETTINGS:\n" + dump(config), "DECISION MEMORY:\n" + (memory or "none, this is the first review"), "MEASURED EVIDENCE:\n" + dump(evidence)])
    decision = run(prompt, output_dir=output_dir, model=model, reasoning_effort=reasoning_effort, timeout_seconds=timeout_seconds)
    (output_dir / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    apply_decision(deepcopy(curriculum), decision, metric_names)
    return decision
