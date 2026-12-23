"""The folder queue between Power Automate and the agent.

Flow 1 (Teams -> OneDrive) drops one JSON file per channel message in ``inbox/``.
This worker claims it (moves it to ``processing/``), asks the agent, writes the reply
as JSON to ``outbox/``, and files the request under ``done/`` or ``failed/``.
Flow 2 (OneDrive -> Teams) picks up each new ``outbox/`` file and posts it as a reply
in the message's thread. Nothing listens on a network port.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path

from .agent import AgentResult, AgentRunner
from .config import BotConfig
from .sessions import SessionStore
from .text import markdown_to_teams_html, split_reset, teams_html_to_text, truncate_markdown

log = logging.getLogger(__name__)

SETTLE_SECONDS = 2        # leave a file alone this long after it appears (OneDrive still writing)
MAX_READ_ATTEMPTS = 5     # unreadable after this many tries -> failed/
OUTBOX_KEEP_DAYS = 2      # older replies move out of outbox/ (Flow 2 has long posted them)


def _safe_name(message_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", message_id)[:120] or "message"


def describe_error(exc: BaseException) -> str:
    """A one-line reason a person on the desk can act on."""
    text = str(exc)
    low = text.lower()
    if "not logged in" in low or "authentication" in low or "api key" in low or "401" in low:
        return ("the bot has no working Anthropic API key on the desk PC "
                "(set ANTHROPIC_API_KEY and restart the worker)")
    if "credit balance" in low or "billing" in low:
        return "the Anthropic account behind the bot is out of credit"
    if "rate limit" in low or "429" in low:
        return "the Anthropic API is rate-limiting the bot; try again in a minute"
    return f"{type(exc).__name__}: {text[:300]}"


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return ""
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}m{secs:02d}s" if minutes else f"{secs}s"


class Worker:
    def __init__(self, cfg: BotConfig, runner: AgentRunner) -> None:
        self.cfg = cfg
        self.runner = runner
        cfg.make_dirs()
        self.sessions = SessionStore(cfg.log_dir / "sessions.json", cfg.session_idle_hours)
        self._read_failures: dict[str, int] = {}

    # --- queue ------------------------------------------------------------------------

    def recover(self) -> None:
        """Put back requests a previous run claimed but never finished."""
        for path in self.cfg.processing.glob("*.json"):
            log.warning("Re-queueing %s left in processing/ by an earlier run", path.name)
            shutil.move(str(path), self.cfg.inbox / path.name)

    def pending(self) -> list[Path]:
        now = time.time()
        files = [p for p in self.cfg.inbox.glob("*.json")
                 if not p.name.startswith(("~", ".")) and now - p.stat().st_mtime >= SETTLE_SECONDS]
        return sorted(files, key=lambda p: p.stat().st_mtime)

    def run_once(self) -> int:
        """Handle everything waiting in the inbox. Returns how many requests were handled."""
        handled = 0
        for path in self.pending():
            try:
                request = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError) as exc:
                tries = self._read_failures.get(path.name, 0) + 1
                self._read_failures[path.name] = tries
                if tries >= MAX_READ_ATTEMPTS:
                    log.error("Giving up on %s: %s", path.name, exc)
                    shutil.move(str(path), self.cfg.failed / path.name)
                continue
            self._read_failures.pop(path.name, None)
            claimed = self.cfg.processing / path.name
            shutil.move(str(path), claimed)
            status = self.handle(request)
            shutil.move(str(claimed), (self.cfg.failed if status == "error" else self.cfg.done)
                        / path.name)
            handled += 1
        self._tidy_outbox()
        return handled

    def run_forever(self, poll_seconds: float = 3.0) -> None:
        self.recover()
        log.info("Watching %s (Ctrl+C to stop)", self.cfg.inbox)
        while True:
            try:
                self.run_once()
                self._heartbeat()
            except Exception:  # noqa: BLE001 - one bad request must not stop the bot
                log.exception("Worker loop error")
            time.sleep(poll_seconds)

    def _heartbeat(self) -> None:
        (self.cfg.log_dir / "heartbeat.txt").write_text(
            datetime.now().replace(microsecond=0).isoformat(), encoding="utf-8")

    def _tidy_outbox(self) -> None:
        cutoff = time.time() - OUTBOX_KEEP_DAYS * 86400
        for path in self.cfg.outbox.glob("*.json"):
            if path.stat().st_mtime < cutoff:
                shutil.move(str(path), self.cfg.done / f"reply_{path.name}")

    # --- one request --------------------------------------------------------------------

    def handle(self, request: dict) -> str:
        """Answer one request and write the reply. Returns the status for the log."""
        message_id = str(request.get("message_id") or "")
        sender_id = str(request.get("from_id") or "").strip().lower()
        sender = str(request.get("from_name") or "").strip()
        question = teams_html_to_text(str(request.get("content") or ""))
        started = datetime.now()

        if not sender_id:  # posted by an app or by the flow itself
            self._audit(request, question, "", "ignored", None)
            return "ignored"
        if sender_id not in self.cfg.allowed_users:
            reply = (f"Sorry {sender or 'there'}, you are not on the list of people I answer "
                     f"from Teams. Ask the desk to add your Teams id `{sender_id}` to "
                     "`allowed_users` in `LNGDesk/config/teams_bot.yaml`.")
            self._reply(request, reply, "refused")
            self._audit(request, question, reply, "refused", None)
            return "refused"

        reset, question = split_reset(question, self.cfg.reset_words)
        if reset:
            self.sessions.clear(sender_id)
        if not question:
            reply = ("Starting a new conversation. What do you need?" if reset
                     else "I got an empty message. What do you need?")
            self._reply(request, reply, "answered")
            self._audit(request, question, reply, "answered", None)
            return "answered"

        session_id = None if reset else self.sessions.get(sender_id)
        try:
            result = asyncio.run(self.runner.run(question, session_id, sender))
        except asyncio.TimeoutError:
            result = AgentResult("", session_id, is_error=True,
                                 error=f"no answer within {self.cfg.timeout_minutes:g} minutes")
        except Exception as exc:  # noqa: BLE001 - always tell the user something
            reason = describe_error(exc)
            known = not reason.startswith(type(exc).__name__)
            log.error("Agent run failed for %s: %s", message_id, reason, exc_info=not known)
            result = AgentResult("", session_id, is_error=True, error=reason)
        result.duration_s = result.duration_s or (datetime.now() - started).total_seconds()

        if result.session_id:
            self.sessions.set(sender_id, result.session_id)

        status = "error" if result.is_error and not result.text else "answered"
        body = result.text.strip()
        if result.is_error:
            body = (body + "\n\n" if body else "") + (
                f"**I could not finish this** ({result.error}). Nothing was guessed to fill "
                "the gap. Try again, narrow the question, or ask from the terminal.")
        body, cut = truncate_markdown(body, self.cfg.max_reply_chars)
        if cut:
            full_path = self.cfg.answers / f"{_safe_name(message_id)}.md"
            full_path.write_text(result.text, encoding="utf-8")
            body += (f"\n\n_(Reply cut to fit Teams. Full answer: `{full_path}`)_")
        footer = " · ".join(x for x in (
            "Marti",
            _fmt_duration(result.duration_s),
            f"${result.cost_usd:.2f}" if result.cost_usd is not None else "",
            "reply `new` to start over",
        ) if x)
        body += f"\n\n_{footer}_"
        self._reply(request, body, status)
        self._audit(request, question, body, status, result)
        return status

    def _reply(self, request: dict, markdown_text: str, status: str) -> Path:
        """Write the reply file Flow 2 posts. It replies in the thread of the root message."""
        root = str(request.get("reply_to_id") or "") or str(request.get("message_id") or "")
        reply = {
            "team_id": request.get("team_id", ""),
            "channel_id": request.get("channel_id", ""),
            "message_id": root,
            "status": status,
            "html": markdown_to_teams_html(markdown_text),
        }
        path = self.cfg.outbox / f"{_safe_name(str(request.get('message_id') or root))}.json"
        tmp = self.cfg.log_dir / (path.name + ".tmp")  # write outside OneDrive, then move in
        tmp.write_text(json.dumps(reply, ensure_ascii=True), encoding="ascii")  # ASCII: safe for base64ToString in Flow 2
        shutil.move(str(tmp), path)
        return path

    def _audit(self, request: dict, question: str, reply: str, status: str,
               result: AgentResult | None) -> None:
        entry = {
            "at": datetime.now().replace(microsecond=0).isoformat(),
            "message_id": request.get("message_id"),
            "from_id": request.get("from_id"),
            "from_name": request.get("from_name"),
            "status": status,
            "question": question,
            "reply": reply,
        }
        if result is not None:
            entry.update(session_id=result.session_id, cost_usd=result.cost_usd,
                         num_turns=result.num_turns, duration_s=result.duration_s,
                         error=result.error, tool_calls=result.tool_calls)
        with (self.cfg.log_dir / "audit.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def stale_heartbeat(cfg: BotConfig, minutes: float = 2) -> bool:
    path = cfg.log_dir / "heartbeat.txt"
    if not path.exists():
        return True
    last = datetime.fromisoformat(path.read_text(encoding="utf-8").strip())
    return datetime.now() - last > timedelta(minutes=minutes)
