"""One running conversation per Teams user, so follow-up messages keep the context."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path


class SessionStore:
    """user id -> Agent SDK session id, saved to a JSON file after every change."""

    def __init__(self, path: Path, idle_hours: float) -> None:
        self.path = path
        self.idle = timedelta(hours=idle_hours)
        self._data: dict[str, dict] = {}
        if path.exists():
            self._data = json.loads(path.read_text(encoding="utf-8") or "{}")

    def get(self, user_id: str, now: datetime | None = None) -> str | None:
        """The session to resume, or None when there is none or it has gone idle."""
        entry = self._data.get(user_id)
        if not entry:
            return None
        last = datetime.fromisoformat(entry["last_used"])
        if (now or datetime.now()) - last > self.idle:
            return None
        return entry["session_id"]

    def set(self, user_id: str, session_id: str, now: datetime | None = None) -> None:
        self._data[user_id] = {
            "session_id": session_id,
            "last_used": (now or datetime.now()).replace(microsecond=0).isoformat(),
        }
        self._save()

    def clear(self, user_id: str) -> None:
        if self._data.pop(user_id, None) is not None:
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=1), encoding="utf-8")
        tmp.replace(self.path)
