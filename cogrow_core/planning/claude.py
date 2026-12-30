"""Planner calls through Claude Code instead of Codex, with the same contract: one prompt, one JSON object, nothing else.

The call has no tools, no settings, no memory and an empty folder, so the planner sees only the evidence that the prompt holds.
Where the model is reached is up to the environment of the calling process, as for any other use of the `claude` command.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile

from cogrow_core.planning.client import _decode_json_reply

SYSTEM = "You are the planner of CoGrow. You have no tools. Answer with exactly one JSON object, without Markdown and without any other text."


def claude_command(model, reasoning_effort):
    return ["claude", "-p", "--model", model, "--effort", reasoning_effort, "--output-format", "json", "--system-prompt", SYSTEM,
            "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"]


KEPT = ("CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC")


def _child_environment():
    """Without what an outer Claude Code session sets for its own children, so that the call is a session of its own."""
    return {k: v for k, v in os.environ.items() if k in KEPT or not k.startswith(("CLAUDE", "AI_AGENT"))}


def decode(text):
    """The JSON object of a reply. A Markdown fence around the whole reply is taken off. Nothing is repaired."""
    fenced = re.fullmatch(r"\s*```(?:json)?\s*\n(.*)\n```\s*", text, re.S)
    decision, _ = _decode_json_reply(fenced[1] if fenced else text)
    if not isinstance(decision, dict):
        raise ValueError("the reply is not one JSON object")
    return decision


def run_claude_json(prompt, *, output_dir, model, reasoning_effort="high", timeout_seconds=1800):
    """Asks once. Keeps the prompt, the raw reply and the errors in output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="cogrow-planner-") as empty, (output_dir / "reply.json").open("w") as reply, (output_dir / "errors.txt").open("w") as errors:
        process = subprocess.Popen(claude_command(model, reasoning_effort), cwd=empty, env=_child_environment(), stdin=subprocess.PIPE, stdout=reply, stderr=errors, text=True, start_new_session=True)
        try:
            process.communicate(prompt, timeout=timeout_seconds)
        except BaseException:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
    if process.returncode:
        raise RuntimeError(f"claude ended with {process.returncode}: {(output_dir / 'errors.txt').read_text()[-500:]} {(output_dir / 'reply.json').read_text()[-500:]}")
    answer = json.loads((output_dir / "reply.json").read_text())
    if answer.get("is_error") or not isinstance(answer.get("result"), str):
        raise RuntimeError(f"claude gave no answer: {str(answer)[:500]}")
    return decode(answer["result"])
