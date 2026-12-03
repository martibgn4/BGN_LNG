"""Running the Marti agent headless through the Claude Agent SDK."""

from __future__ import annotations

import asyncio
import logging
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from .config import BotConfig
from .gate import GATED_TOOLS, READ_ONLY_TOOLS, ToolGate

log = logging.getLogger(__name__)

TEAMS_APPENDIX = """

## You are answering in Microsoft Teams

This conversation is not the terminal. {sender} posted the question in the desk's Teams
channel on {today}, and your final message is posted back to that channel as the reply.

- **Nobody can answer you mid-task.** You have no AskUserQuestion tool here. Follow the
  "If you cannot" branch of Rule 2: put a `QUESTIONS FOR THE DESK` section at the top of
  your reply, each question with the default you would use and what it moves. The user
  answers in their next message, which arrives in this same conversation.
- **Write for a chat window.** Lead with the answer. Markdown renders (headings, bold,
  bullets, tables, code), so keep tables narrow, at most about 8 columns. No preamble about
  what you are going to do, and no tool-by-tool narration. Keep the Sources block.
- **Files.** You can only write under {write_paths}. Anything else you would normally edit
  (config, the port DB through Edit, the playbook) goes in your reply as a change for the
  user to make from the terminal. A file you produce (a workbook, a deal folder) is
  mentioned by its full path.
- **Environment on this PC.** Work from `{repo}` with `C:\\Marti\\env_local\\Scripts\\python.exe`
  (`python -m LNGDesk.<module>`). The `python_tests_2` paths above do not exist here.
- Some commands are refused from Teams (deleting, moving, git writes, network tools,
  sending mail). If one is refused, do the task another way or say it needs the terminal.
"""


@dataclass
class AgentResult:
    text: str
    session_id: str | None
    is_error: bool = False
    cost_usd: float | None = None
    num_turns: int | None = None
    duration_s: float | None = None
    tool_calls: list[str] = field(default_factory=list)
    error: str = ""


class AgentRunner(Protocol):
    async def run(self, prompt: str, session_id: str | None, sender: str) -> AgentResult: ...


def build_system_prompt(cfg: BotConfig, sender: str, today: datetime | None = None) -> str:
    """The agent file's body (frontmatter dropped) plus the Teams rules."""
    raw = cfg.agent_file.read_text(encoding="utf-8")
    body = raw.split("---", 2)[2] if raw.startswith("---") else raw
    return body.strip() + TEAMS_APPENDIX.format(
        sender=sender or "A desk member",
        today=(today or datetime.now()).strftime("%a %d-%b-%y %H:%M"),
        write_paths=", ".join(f"`{p}`" for p in cfg.write_paths) or "nothing",
        repo=cfg.repo_root,
    )


class SdkAgentRunner:
    """Runs one question through ``claude_agent_sdk.query`` and returns the final reply."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.gate = ToolGate(cfg.repo_root, cfg.write_paths, cfg.bash_deny_patterns)

    def _options(self, session_id: str | None, sender: str, tool_calls: list[str]):
        from claude_agent_sdk import (CanUseToolShadowedWarning, ClaudeAgentOptions,
                                      PermissionResultAllow, PermissionResultDeny)

        # Read/Grep/Glob skipping the gate is the point of allowed_tools here.
        warnings.filterwarnings("ignore", category=CanUseToolShadowedWarning)

        async def can_use_tool(tool_name, tool_input, context):
            decision = self.gate.check(tool_name, tool_input)
            summary = str(tool_input.get("command") or tool_input.get("file_path")
                          or tool_input.get("description") or "")[:200]
            tool_calls.append(f"{'OK ' if decision.allow else 'NO '}{tool_name}: {summary}")
            if decision.allow:
                return PermissionResultAllow()
            log.warning("Refused %s: %s", tool_name, summary)
            return PermissionResultDeny(message=decision.reason)

        return ClaudeAgentOptions(
            system_prompt=build_system_prompt(self.cfg, sender),
            cwd=str(self.cfg.repo_root),
            model=self.cfg.model,
            effort=self.cfg.effort,
            tools=READ_ONLY_TOOLS + GATED_TOOLS,
            allowed_tools=list(READ_ONLY_TOOLS),
            permission_mode="default",
            can_use_tool=can_use_tool,
            setting_sources=["project"],  # the repo's .claude/agents, not the user's settings
            max_turns=self.cfg.max_turns,
            max_budget_usd=self.cfg.max_budget_usd,
            resume=session_id,
            stderr=lambda line: log.debug("cli: %s", line.rstrip()),
        )

    async def _run_once(self, prompt: str, session_id: str | None, sender: str) -> AgentResult:
        from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, query

        tool_calls: list[str] = []
        last_text: list[str] = []
        result: ResultMessage | None = None
        started = datetime.now()

        async def consume():
            nonlocal result, last_text
            async for message in query(prompt=prompt,
                                       options=self._options(session_id, sender, tool_calls)):
                if isinstance(message, AssistantMessage) and message.parent_tool_use_id is None:
                    texts = [b.text for b in message.content if isinstance(b, TextBlock)]
                    if texts:
                        last_text = texts
                elif isinstance(message, ResultMessage):
                    result = message

        await asyncio.wait_for(consume(), timeout=self.cfg.timeout_minutes * 60)
        duration = (datetime.now() - started).total_seconds()
        if result is None:
            return AgentResult("\n\n".join(last_text), session_id, is_error=True,
                               duration_s=duration, tool_calls=tool_calls,
                               error="The agent stopped without a final result.")
        text = result.result or "\n\n".join(last_text)
        error = ""
        if result.is_error:
            error = "; ".join(result.errors or []) or result.subtype
        return AgentResult(text=text, session_id=result.session_id, is_error=result.is_error,
                           cost_usd=result.total_cost_usd, num_turns=result.num_turns,
                           duration_s=duration, tool_calls=tool_calls, error=error)

    async def run(self, prompt: str, session_id: str | None, sender: str) -> AgentResult:
        if session_id:
            try:
                res = await self._run_once(prompt, session_id, sender)
                if not (res.is_error and not res.text):
                    return res
                log.warning("Resuming session %s failed (%s); starting a new one.",
                            session_id, res.error)
            except asyncio.TimeoutError:
                raise
            except Exception as exc:  # noqa: BLE001 - a lost session must not lose the question
                log.warning("Resuming session %s failed (%s); starting a new one.", session_id, exc)
            res = await self._run_once(prompt, None, sender)
            res.text = ("_(Earlier context was lost, so this is a fresh conversation.)_\n\n"
                        + res.text)
            return res
        return await self._run_once(prompt, None, sender)
