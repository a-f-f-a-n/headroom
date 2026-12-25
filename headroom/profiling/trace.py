"""Structured JSONL trace writer for scheduler observability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class TraceWriter:
    """Writes scheduling and lifecycle events as newline-delimited JSON."""

    def __init__(self, path: str | Path | None = None, enabled: bool = True) -> None:
        self.path = Path(path) if path is not None else None
        self.enabled = enabled
        self._events: list[dict[str, Any]] = []
        self._fh = None
        if self.enabled and self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("w", encoding="utf-8")

    def log(self, event_type: str, time_s: float, **fields: Any) -> None:
        if not self.enabled:
            return
        record = {"event": event_type, "time_s": round(time_s, 6), **fields}
        if self._fh is not None:
            self._fh.write(json.dumps(record, default=str) + "\n")
        else:
            self._events.append(record)

    @property
    def events(self) -> list[dict[str, Any]]:
        return list(self._events)

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
