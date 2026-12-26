"""Tamper-evident SHA-256 chained SQLite audit ledger."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GENESIS = "0" * 64


def _h(seq: int, ts: str, stage: str, ev: str, payload: str, prev: str) -> str:
    return hashlib.sha256(f"{seq}|{ts}|{stage}|{ev}|{payload}|{prev}".encode("utf-8")).hexdigest()


class AuditLedger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    seq INTEGER PRIMARY KEY,
                    ts_utc TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL
                )
                """
            )
            con.commit()

    def reset(self) -> None:
        with sqlite3.connect(self.path) as con:
            con.execute("DELETE FROM audit_events")
            con.commit()

    def append(self, stage: str, event_type: str, payload: dict[str, Any]) -> str:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        pj = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        with sqlite3.connect(self.path) as con:
            row = con.execute("SELECT seq, event_hash FROM audit_events ORDER BY seq DESC LIMIT 1").fetchone()
            seq, prev = (1, GENESIS) if row is None else (int(row[0]) + 1, str(row[1]))
            eh = _h(seq, ts, stage, event_type, pj, prev)
            con.execute("INSERT INTO audit_events VALUES (?,?,?,?,?,?,?)", (seq, ts, stage, event_type, pj, prev, eh))
            con.commit()
        return eh

    def verify(self) -> dict[str, Any]:
        with sqlite3.connect(self.path) as con:
            rows = con.execute("SELECT seq, ts_utc, stage, event_type, payload_json, prev_hash, event_hash FROM audit_events ORDER BY seq ASC").fetchall()
        exp = GENESIS
        for i, (seq, ts, st, ev, pj, prev, eh) in enumerate(rows, start=1):
            if seq != i or prev != exp or _h(seq, ts, st, ev, pj, prev) != eh:
                return {"valid": False, "rows": len(rows), "broken_at": seq}
            exp = eh
        return {"valid": True, "rows": len(rows), "head_hash": exp}
