"""Crash-safe persistence for the live/paper runner.

- ``state.json``: full snapshot (sleeves, pending orders, risk manager, runner cursors),
  written atomically (temp file + rename) after every step that changes anything, so a
  restart resumes exactly where it stopped.
- ``fills.jsonl`` / ``equity.csv`` / ``events.jsonl``: append-only journals for audit and
  for the ``status`` / ``report`` commands.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from coinbot.core.types import Fill


def _default(o: Any) -> Any:
    if isinstance(o, datetime):
        return o.isoformat()
    if hasattr(o, "isoformat"):
        return o.isoformat()
    if hasattr(o, "value"):  # Enums
        return o.value
    if isinstance(o, set):
        return sorted(o)
    if hasattr(o, "item"):  # numpy scalars
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o)}")


class StateStore:
    def __init__(self, root: str | Path, mode: str) -> None:
        # paper and live never share state
        self.dir = Path(root) / mode
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.fills_path = self.dir / "fills.jsonl"
        self.equity_path = self.dir / "equity.csv"
        self.events_path = self.dir / "events.jsonl"

    # ------------------------------------------------------------------ snapshot
    def load(self) -> dict[str, Any] | None:
        if not self.state_path.exists():
            return None
        with open(self.state_path, encoding="utf-8") as f:
            return json.load(f)

    def save(self, state: dict[str, Any]) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".state-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(state, f, default=_default, ensure_ascii=False, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.state_path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    # ------------------------------------------------------------------ journals
    def append_fills(self, fills: list[Fill]) -> None:
        if not fills:
            return
        with open(self.fills_path, "a", encoding="utf-8") as f:
            for fl in fills:
                f.write(json.dumps(asdict(fl), default=_default, ensure_ascii=False) + "\n")

    def append_event(self, time: datetime, kind: str, message: str, **extra: Any) -> None:
        rec = {"time": time, "kind": kind, "message": message, **extra}
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=_default, ensure_ascii=False) + "\n")

    def append_equity(self, time: datetime, total: float, by_sleeve: dict[str, float]) -> None:
        new = not self.equity_path.exists()
        cols = ["time", "total", *sorted(by_sleeve)]
        with open(self.equity_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(cols)
            w.writerow([time.isoformat(), f"{total:.2f}", *[f"{by_sleeve[k]:.2f}" for k in sorted(by_sleeve)]])

    def read_fills(self, limit: int | None = None) -> list[dict[str, Any]]:
        if not self.fills_path.exists():
            return []
        with open(self.fills_path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        return rows[-limit:] if limit else rows

    def read_events(self, limit: int | None = None) -> list[dict[str, Any]]:
        if not self.events_path.exists():
            return []
        with open(self.events_path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        return rows[-limit:] if limit else rows
