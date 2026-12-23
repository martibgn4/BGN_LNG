"""Settings for the Teams bot, read from ``LNGDesk/config/teams_bot.yaml``."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]  # .../BGN_LNG
DEFAULT_CONFIG = REPO_ROOT / "LNGDesk" / "config" / "teams_bot.yaml"


def _expand(value: str) -> str:
    """Expand ${VAR} and ~. An unset variable is an error, not an empty string."""

    def sub(match: re.Match) -> str:
        name = match.group(1)
        if name not in os.environ:
            raise KeyError(
                f"Environment variable {name} is not set (used in teams_bot.yaml). "
                "On the desk PC it comes from the OneDrive for Business client."
            )
        return os.environ[name]

    return os.path.expanduser(re.sub(r"\$\{(\w+)\}", sub, value))


def _repo_path(value: str) -> Path:
    path = Path(_expand(value))
    return path if path.is_absolute() else REPO_ROOT / path


@dataclass
class BotConfig:
    exchange_dir: Path
    allowed_users: list[str]
    agent_file: Path
    model: str
    effort: str
    max_turns: int
    max_budget_usd: float
    timeout_minutes: float
    session_idle_hours: float
    reset_words: list[str]
    write_paths: list[str]
    bash_deny_patterns: list[str]
    max_reply_chars: int
    log_dir: Path
    repo_root: Path = field(default=REPO_ROOT)

    # Folders inside exchange_dir. Flow 1 writes inbox, Flow 2 watches outbox.
    @property
    def inbox(self) -> Path:
        return self.exchange_dir / "inbox"

    @property
    def outbox(self) -> Path:
        return self.exchange_dir / "outbox"

    @property
    def answers(self) -> Path:
        return self.exchange_dir / "answers"

    @property
    def processing(self) -> Path:
        return self.exchange_dir / "processing"

    @property
    def done(self) -> Path:
        return self.exchange_dir / "done"

    @property
    def failed(self) -> Path:
        return self.exchange_dir / "failed"

    def make_dirs(self) -> None:
        for path in (self.inbox, self.outbox, self.answers, self.processing,
                     self.done, self.failed, self.log_dir):
            path.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path | None = None, **overrides) -> BotConfig:
    """Read the YAML config. ``overrides`` replace raw YAML values (used by tests)."""
    raw = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8")) or {}
    raw.update(overrides)
    exchange = raw["exchange_dir"]
    return BotConfig(
        exchange_dir=exchange if isinstance(exchange, Path) else Path(_expand(exchange)),
        allowed_users=[str(u).strip().lower() for u in (raw.get("allowed_users") or [])],
        agent_file=_repo_path(raw.get("agent_file", ".claude/agents/marti.md")),
        model=raw.get("model", "claude-opus-5-5"),
        effort=raw.get("effort", "high"),
        max_turns=int(raw.get("max_turns", 80)),
        max_budget_usd=float(raw.get("max_budget_usd", 8.0)),
        timeout_minutes=float(raw.get("timeout_minutes", 25)),
        session_idle_hours=float(raw.get("session_idle_hours", 8)),
        reset_words=[w.lower() for w in raw.get("reset_words", ["new", "/new", "reset"])],
        write_paths=list(raw.get("write_paths") or []),
        bash_deny_patterns=list(raw.get("bash_deny_patterns") or []),
        max_reply_chars=int(raw.get("max_reply_chars", 20000)),
        log_dir=raw["log_dir"] if isinstance(raw.get("log_dir"), Path)
        else _repo_path(raw.get("log_dir", "LNGDesk/output/teams_bot")),
    )
