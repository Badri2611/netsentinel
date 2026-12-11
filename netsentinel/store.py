"""SQLite alert storage (one short-lived connection per call -> safe across API threads)."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

from . import config

SCHEMA = """CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, source TEXT NOT NULL, kind TEXT NOT NULL,
    severity TEXT NOT NULL, score REAL NOT NULL, threshold REAL NOT NULL, summary TEXT NOT NULL,
    detail TEXT NOT NULL, acknowledged INTEGER NOT NULL DEFAULT 0)"""


def _conn():
    c = sqlite3.connect(config.DB_PATH, timeout=10); c.row_factory = sqlite3.Row
    c.execute(SCHEMA); return c


def add_alert(source, kind, severity, score, threshold, summary, detail) -> int:
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_conn()) as c, c:
        cur = c.execute("INSERT INTO alerts (ts,source,kind,severity,score,threshold,summary,detail) VALUES (?,?,?,?,?,?,?,?)",
                        (ts, source, kind, severity, float(score), float(threshold), summary, json.dumps(detail)))
        return cur.lastrowid


def list_alerts(limit=200, severity=None, kind=None, acknowledged=None) -> list[dict]:
    q, args = "SELECT * FROM alerts WHERE 1=1", []
    for col, val in (("severity", severity), ("kind", kind)):
        if val: q += f" AND {col}=?"; args.append(val)
    if acknowledged is not None: q += " AND acknowledged=?"; args.append(int(acknowledged))
    q += " ORDER BY id DESC LIMIT ?"; args.append(limit)
    with closing(_conn()) as c:
        rows = [dict(r) for r in c.execute(q, args)]
    for r in rows: r["detail"] = json.loads(r["detail"]); r["acknowledged"] = bool(r["acknowledged"])
    return rows


def acknowledge(alert_id: int) -> bool:
    with closing(_conn()) as c, c:
        return c.execute("UPDATE alerts SET acknowledged=1 WHERE id=?", (alert_id,)).rowcount > 0


def clear() -> int:
    with closing(_conn()) as c, c:
        return c.execute("DELETE FROM alerts").rowcount


def stats() -> dict:
    since = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat(timespec="seconds")
    with closing(_conn()) as c:
        one = lambda q, *a: c.execute(q, a).fetchone()[0]
        group = lambda col: {r[0]: r[1] for r in c.execute(f"SELECT {col}, COUNT(*) FROM alerts GROUP BY {col}")}
        return {"total": one("SELECT COUNT(*) FROM alerts"), "last_24h": one("SELECT COUNT(*) FROM alerts WHERE ts>=?", since),
                "unacknowledged": one("SELECT COUNT(*) FROM alerts WHERE acknowledged=0"),
                "by_severity": group("severity"), "by_kind": group("kind")}
