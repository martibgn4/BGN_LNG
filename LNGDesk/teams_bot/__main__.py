"""Command line for the Teams bot. Run from C:\\Marti\\BGN_LNG with the desk env:

    python -m LNGDesk.teams_bot status            # folders, allowed users, is the worker alive
    python -m LNGDesk.teams_bot run               # the worker: leave it running
    python -m LNGDesk.teams_bot run --once        # handle what is in the inbox, then stop
    python -m LNGDesk.teams_bot ask "TTF Apr-27 settle?"      # ask the agent here, no Teams
    python -m LNGDesk.teams_bot simulate "TTF Apr-27 settle?" # drop a fake Teams message in the inbox
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime

from .agent import SdkAgentRunner
from .config import load_config
from .worker import Worker, describe_error, stale_heartbeat


def _logging(cfg) -> None:
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(cfg.log_dir / "worker.log", encoding="utf-8")],
    )


def cmd_status(cfg, _args) -> int:
    cfg.make_dirs()
    count = lambda d: len(list(d.glob("*.json")))  # noqa: E731
    print(f"Exchange folder : {cfg.exchange_dir}")
    print(f"  inbox {count(cfg.inbox)} | processing {count(cfg.processing)} | "
          f"outbox {count(cfg.outbox)} | done {count(cfg.done)} | failed {count(cfg.failed)}")
    print(f"Allowed users   : {len(cfg.allowed_users)}"
          + ("  (nobody can ask yet: add ids to teams_bot.yaml)" if not cfg.allowed_users else ""))
    print(f"Agent           : {cfg.agent_file.relative_to(cfg.repo_root)} on {cfg.model}, "
          f"effort {cfg.effort}, max ${cfg.max_budget_usd:g} and {cfg.timeout_minutes:g} min a question")
    print(f"API key         : {'ANTHROPIC_API_KEY is set' if os.environ.get('ANTHROPIC_API_KEY') else 'ANTHROPIC_API_KEY not set (the SDK falls back to a Claude login, if any)'}")
    print(f"Worker          : {'NOT running (no heartbeat in the last 2 min)' if stale_heartbeat(cfg) else 'running'}")
    print(f"Logs            : {cfg.log_dir}")
    return 0


def cmd_run(cfg, args) -> int:
    _logging(cfg)
    worker = Worker(cfg, SdkAgentRunner(cfg))
    if args.once:
        worker.recover()
        print(f"Handled {worker.run_once()} request(s).")
        return 0
    try:
        worker.run_forever(poll_seconds=args.poll)
    except KeyboardInterrupt:
        print("Stopped.")
    return 0


def cmd_ask(cfg, args) -> int:
    _logging(cfg)
    try:
        result = asyncio.run(SdkAgentRunner(cfg).run(args.question, None, args.sender))
    except Exception as exc:  # noqa: BLE001
        print(f"The agent could not run: {describe_error(exc)}")
        return 1
    print(result.text)
    print(f"\n--- error={result.is_error} {result.error} | cost=${result.cost_usd} | "
          f"turns={result.num_turns} | {result.duration_s:.0f}s | session={result.session_id}")
    for call in result.tool_calls:
        print("   ", call)
    return 1 if result.is_error else 0


def cmd_simulate(cfg, args) -> int:
    """Write the same file Flow 1 writes, so the worker can be tested without Teams."""
    cfg.make_dirs()
    message_id = str(int(time.time() * 1000))
    request = {
        "message_id": message_id,
        "reply_to_id": "",
        "team_id": "simulated-team",
        "channel_id": "simulated-channel",
        "from_id": args.from_id or (cfg.allowed_users[0] if cfg.allowed_users else "simulated-user"),
        "from_name": args.sender,
        "content": f"<p>{args.question}</p>",
        "created": datetime.now().isoformat(),
    }
    path = cfg.inbox / f"{message_id}.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    print(f"Wrote {path}\nThe reply will appear as {cfg.outbox / path.name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m LNGDesk.teams_bot", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="YAML config (default LNGDesk/config/teams_bot.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    p = sub.add_parser("run")
    p.add_argument("--once", action="store_true")
    p.add_argument("--poll", type=float, default=3.0, help="seconds between inbox checks")
    p = sub.add_parser("ask")
    p.add_argument("question")
    p.add_argument("--as", dest="sender", default="Terminal test")
    p = sub.add_parser("simulate")
    p.add_argument("question")
    p.add_argument("--as", dest="sender", default="Simulated user")
    p.add_argument("--from-id", help="Teams user id to send as (default: first allowed user)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    return {"status": cmd_status, "run": cmd_run, "ask": cmd_ask,
            "simulate": cmd_simulate}[args.command](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
