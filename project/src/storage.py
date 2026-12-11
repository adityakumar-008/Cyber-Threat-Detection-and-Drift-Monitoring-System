"""
storage.py
----------
SQLite persistence for the system's two log types (matching the "D3
Detection & Drift Logs" data store in the project's DFD / ER diagram):

  - threat_alerts : every flow the model flagged Suspicious/Malicious
  - drift_checks  : the result of every drift-monitoring run

Without this, alerts only ever lived in memory and vanished on
restart. This module gives the system a real, queryable log so the
Threat Logs and Drift Monitoring pages have persistent history to show.
"""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS threat_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_at TEXT NOT NULL,
    event_time TEXT NOT NULL,
    attack_type TEXT,
    src_ip TEXT,
    dst_ip TEXT,
    protocol TEXT,
    severity TEXT,
    confidence REAL
);

CREATE TABLE IF NOT EXISTS drift_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    checked_at TEXT NOT NULL,
    status TEXT,
    n_drifting INTEGER,
    n_features INTEGER,
    feature_scores_json TEXT
);

CREATE TABLE IF NOT EXISTS logged_batches (
    fingerprint TEXT PRIMARY KEY,
    logged_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_threat_time ON threat_alerts(event_time DESC);
CREATE INDEX IF NOT EXISTS idx_drift_time ON drift_checks(checked_at DESC);
"""


@contextmanager
def _conn(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path=DB_PATH):
    with _conn(db_path) as conn:
        conn.executescript(SCHEMA)


def log_threats(scored_df, db_path=DB_PATH, fingerprint=None):
    """Bulk-insert every Suspicious/Malicious row from a scored batch.

    If `fingerprint` (identifies data + model) was already logged, nothing
    is inserted, so restarting the app does not create duplicate alerts."""
    if fingerprint:
        with _conn(db_path) as conn:
            if conn.execute("SELECT 1 FROM logged_batches WHERE fingerprint=?",
                            (fingerprint,)).fetchone():
                return 0
    threats = scored_df[scored_df["predicted_label"].isin(["Suspicious", "Malicious"])]
    now = datetime.now().isoformat(timespec="seconds")
    rows = [
        (now, r.timestamp.isoformat(timespec="seconds"),
         r.attack_type if r.attack_type not in (None, "Benign", "None") else "Anomaly",
         r.src_ip, r.dst_ip, r.protocol, r.predicted_label, float(r.confidence))
        for r in threats.itertuples()
    ]
    with _conn(db_path) as conn:
        conn.executemany(
            """INSERT INTO threat_alerts
               (logged_at, event_time, attack_type, src_ip, dst_ip, protocol, severity, confidence)
               VALUES (?,?,?,?,?,?,?,?)""",
            rows,
        )
        if fingerprint:
            conn.execute("INSERT OR IGNORE INTO logged_batches VALUES (?,?)", (fingerprint, now))
    return len(rows)


def log_drift(drift_result, db_path=DB_PATH):
    now = datetime.now().isoformat(timespec="seconds")
    with _conn(db_path) as conn:
        conn.execute(
            """INSERT INTO drift_checks
               (checked_at, status, n_drifting, n_features, feature_scores_json)
               VALUES (?,?,?,?,?)""",
            (now, drift_result["status"], drift_result["n_drifting"],
             drift_result["n_features"], json.dumps(drift_result["feature_scores"])),
        )


def get_threat_logs(limit=200, severity=None, db_path=DB_PATH):
    q = "SELECT * FROM threat_alerts"
    params = []
    if severity:
        q += " WHERE severity = ?"
        params.append(severity)
    q += " ORDER BY event_time DESC LIMIT ?"
    params.append(limit)
    with _conn(db_path) as conn:
        rows = conn.execute(q, params).fetchall()
    return [dict(r) for r in rows]


def get_drift_history(limit=30, db_path=DB_PATH):
    with _conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM drift_checks ORDER BY checked_at DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["feature_scores"] = json.loads(d.pop("feature_scores_json"))
        out.append(d)
    return out


def counts(db_path=DB_PATH):
    with _conn(db_path) as conn:
        n_threats = conn.execute("SELECT COUNT(*) FROM threat_alerts").fetchone()[0]
        n_drift = conn.execute("SELECT COUNT(*) FROM drift_checks").fetchone()[0]
    return {"threat_alerts": n_threats, "drift_checks": n_drift}


if __name__ == "__main__":
    init_db()
    print("Initialized", DB_PATH)
    print(counts())
