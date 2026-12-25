"""Local SQLite WAL Database for Nextronic AquaPure AI."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from typing import Any

import config as cfg

_DB_LOCK = threading.RLock()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(cfg.MEMORY_DB_PATH), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_db() -> None:
    with _DB_LOCK:
        with _connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS telemetry_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    state_id INTEGER NOT NULL,
                    state_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    high_accuracy_locked INTEGER NOT NULL DEFAULT 0,
                    temp_c REAL,
                    tds_before_v REAL,
                    tds_before_ppm REAL,
                    tds_after_v REAL,
                    tds_after_ppm REAL,
                    tds_rejection_pct REAL,
                    flow_hz REAL,
                    flow_lpm REAL,
                    float_closed INTEGER,
                    est_ph REAL,
                    bio_risk_index REAL,
                    active_relays_json TEXT
                );

                CREATE TABLE IF NOT EXISTS state_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    prev_state TEXT,
                    new_state TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    trigger_source TEXT NOT NULL,
                    applied_relays TEXT,
                    summary TEXT
                );

                CREATE TABLE IF NOT EXISTS relay_actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    relay_id INTEGER NOT NULL,
                    relay_name TEXT NOT NULL,
                    action TEXT NOT NULL,
                    source TEXT NOT NULL,
                    note TEXT
                );

                CREATE TABLE IF NOT EXISTS ai_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    actions_json TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_tel_ts ON telemetry_log(ts DESC);
                CREATE INDEX IF NOT EXISTS idx_evt_ts ON state_events(ts DESC);
                CREATE INDEX IF NOT EXISTS idx_rel_ts ON relay_actions(ts DESC);
                """
            )


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def log_telemetry(sample: dict[str, Any]) -> None:
    with _DB_LOCK:
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO telemetry_log (
                    ts, mode, state_id, state_name, confidence, high_accuracy_locked,
                    temp_c, tds_before_v, tds_before_ppm, tds_after_v, tds_after_ppm,
                    tds_rejection_pct, flow_hz, flow_lpm, float_closed,
                    est_ph, bio_risk_index, active_relays_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sample.get("timestamp") or _now(),
                    str(sample.get("mode", "LIVE")),
                    int(sample.get("state_id", 0)),
                    str(sample.get("state_name", "PURE_OPTIMAL")),
                    float(sample.get("confidence", 0.0)),
                    1 if sample.get("high_accuracy_locked") else 0,
                    sample.get("temp_c"),
                    sample.get("tds_before_v"),
                    sample.get("tds_before_ppm"),
                    sample.get("tds_after_v"),
                    sample.get("tds_after_ppm"),
                    sample.get("tds_rejection_pct"),
                    sample.get("flow_hz"),
                    sample.get("flow_lpm"),
                    1 if sample.get("float_closed") else 0,
                    sample.get("est_ph"),
                    sample.get("bio_risk_index"),
                    json.dumps(sample.get("active_relays", [])),
                ),
            )


def log_state_event(
    prev_state: str,
    new_state: str,
    confidence: float,
    trigger_source: str,
    applied_relays: list[int],
    summary: str = "",
) -> None:
    with _DB_LOCK:
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO state_events (ts, prev_state, new_state, confidence, trigger_source, applied_relays, summary)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (_now(), prev_state, new_state, float(confidence), trigger_source, json.dumps(applied_relays), summary),
            )


def log_relay_action(relay_id: int, relay_name: str, action: str, source: str = "manual", note: str = "") -> None:
    with _DB_LOCK:
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO relay_actions (ts, relay_id, relay_name, action, source, note)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (_now(), int(relay_id), str(relay_name), str(action), str(source), str(note)),
            )


def log_ai_message(role: str, content: str, actions: Any = None) -> None:
    with _DB_LOCK:
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO ai_messages (ts, role, content, actions_json)
                VALUES (?, ?, ?, ?)
                """,
                (_now(), str(role), str(content), json.dumps(actions or [], ensure_ascii=False)),
            )


def get_recent_telemetry(limit: int = 200) -> list[dict[str, Any]]:
    with _DB_LOCK:
        with _connect() as conn:
            rows = conn.execute(
                "SELECT * FROM telemetry_log ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]


def get_recent_events(limit: int = 120) -> list[dict[str, Any]]:
    with _DB_LOCK:
        with _connect() as conn:
            rows = conn.execute(
                "SELECT * FROM state_events ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]


def get_recent_relay_actions(limit: int = 120) -> list[dict[str, Any]]:
    with _DB_LOCK:
        with _connect() as conn:
            rows = conn.execute(
                "SELECT * FROM relay_actions ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]


def get_recent_ai_messages(limit: int = 60) -> list[dict[str, Any]]:
    with _DB_LOCK:
        with _connect() as conn:
            rows = conn.execute(
                "SELECT * FROM ai_messages ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            out = []
            for r in reversed(rows):
                d = dict(r)
                try:
                    d["actions"] = json.loads(d.get("actions_json") or "[]")
                except Exception:
                    d["actions"] = []
                out.append(d)
            return out


def get_dashboard_summary() -> dict[str, Any]:
    with _DB_LOCK:
        with _connect() as conn:
            total_tel = conn.execute("SELECT COUNT(*) FROM telemetry_log").fetchone()[0]
            total_evt = conn.execute("SELECT COUNT(*) FROM state_events").fetchone()[0]
            total_rel = conn.execute("SELECT COUNT(*) FROM relay_actions").fetchone()[0]
            total_ai = conn.execute("SELECT COUNT(*) FROM ai_messages").fetchone()[0]
            dist_rows = conn.execute(
                "SELECT state_name, COUNT(*) as cnt FROM telemetry_log GROUP BY state_name ORDER BY cnt DESC"
            ).fetchall()
            return {
                "total_telemetry": total_tel,
                "total_events": total_evt,
                "total_relay_actions": total_rel,
                "total_ai_messages": total_ai,
                "state_distribution": {r["state_name"]: r["cnt"] for r in dist_rows},
                "recent_events": get_recent_events(50),
                "recent_relay_actions": get_recent_relay_actions(50),
                "recent_ai_messages": get_recent_ai_messages(40),
            }


def clear_history() -> None:
    with _DB_LOCK:
        with _connect() as conn:
            conn.executescript(
                """
                DELETE FROM telemetry_log;
                DELETE FROM state_events;
                DELETE FROM relay_actions;
                """
            )
