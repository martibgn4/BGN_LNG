"""Which tool calls the agent may make when the question comes from Teams.

Read, Grep and Glob are pre-approved in the agent options and never reach this gate.
Everything else does: Bash runs unless a deny pattern matches, Edit and Write run only
inside the configured write paths, subagents (the Agent tool) run under this same gate,
and any other tool is refused with a reason the agent can read and work around.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

READ_ONLY_TOOLS = ["Read", "Grep", "Glob"]
GATED_TOOLS = ["Bash", "Edit", "Write", "Agent"]
WRITE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}


@dataclass
class Decision:
    allow: bool
    reason: str = ""


class ToolGate:
    def __init__(self, repo_root: Path, write_paths: list[str], bash_deny_patterns: list[str]):
        self.repo_root = repo_root.resolve()
        self.write_roots = [(self.repo_root / p).resolve() for p in write_paths]
        self.deny = [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in bash_deny_patterns]

    def check(self, tool: str, tool_input: dict) -> Decision:
        if tool in READ_ONLY_TOOLS or tool == "Agent":
            return Decision(True)
        if tool == "Bash":
            command = str(tool_input.get("command", ""))
            for pattern in self.deny:
                if pattern.search(command):
                    return Decision(False, (
                        "Refused from Teams: this command matches the bot's deny list "
                        f"({pattern.pattern}). Do the task another way, or tell the user it "
                        "has to be done from the terminal."))
            return Decision(True)
        if tool in WRITE_TOOLS:
            raw = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
            path = Path(raw)
            path = (path if path.is_absolute() else self.repo_root / path).resolve()
            if any(path == root or root in path.parents for root in self.write_roots):
                return Decision(True)
            allowed = ", ".join(str(r.relative_to(self.repo_root)) for r in self.write_roots)
            return Decision(False, (
                f"Refused from Teams: writing {raw} is not allowed. From Teams you may only "
                f"write under: {allowed}. Put the change in your reply for the user to make."))
        return Decision(False, f"Refused from Teams: the {tool} tool is not available here.")
