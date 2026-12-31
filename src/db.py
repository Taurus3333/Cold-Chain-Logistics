"""SQLite persistence: shipments, telemetry, equipment, incidents, actions, audit events."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from src.config import DB_PATH, get_logger
from src.scenarios import READING_INTERVAL_MIN, build_scenarios

log = get_logger("db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS shipments(
  shipment_id TEXT PRIMARY KEY, scenario TEXT, cargo_type TEXT, origin TEXT, destination TEXT,
  lat REAL, lon REAL, carrier TEXT, cursor_seq INTEGER, is_synthetic INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS telemetry(
  shipment_id TEXT, seq INTEGER, ts TEXT, temp_c REAL, is_synthetic INTEGER DEFAULT 1,
  PRIMARY KEY(shipment_id, seq));
CREATE TABLE IF NOT EXISTS future_telemetry(
  shipment_id TEXT, branch TEXT, seq INTEGER, ts TEXT, temp_c REAL,
  PRIMARY KEY(shipment_id, branch, seq));
CREATE TABLE IF NOT EXISTS equipment(
  shipment_id TEXT PRIMARY KEY, unit_status TEXT, compressor TEXT, setpoint_c REAL,
  door_open INTEGER, sensor_status TEXT, alarm_code TEXT, last_service_days INTEGER);
CREATE TABLE IF NOT EXISTS incidents(
  incident_id TEXT PRIMARY KEY, shipment_id TEXT, event_type TEXT, severity TEXT, status TEXT,
  escalation_level TEXT, summary TEXT, created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS actions(
  idem_key TEXT PRIMARY KEY, incident_id TEXT, tool TEXT, args TEXT, result TEXT, status TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, thread_id TEXT, incident_id TEXT, node TEXT, kind TEXT, payload TEXT);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@contextmanager
def conn_ctx():
    c = sqlite3.connect(DB_PATH, timeout=10)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db():
    with conn_ctx() as c:
        c.executescript(SCHEMA)


def _seed_one(c, key: str, spec: dict):
    sid = spec["shipment_id"]
    for t in ("telemetry", "future_telemetry", "equipment", "shipments"):
        c.execute(f"DELETE FROM {t} WHERE shipment_id=?", (sid,))
    c.execute("DELETE FROM actions WHERE incident_id IN (SELECT incident_id FROM incidents WHERE shipment_id=?)", (sid,))
    c.execute("DELETE FROM incidents WHERE shipment_id=?", (sid,))
    hist = spec["history"]
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0, minute=(datetime.now(timezone.utc).minute // 10) * 10)
    start = end - timedelta(minutes=READING_INTERVAL_MIN * (len(hist) - 1))
    ts = lambda i: (start + timedelta(minutes=READING_INTERVAL_MIN * i)).isoformat()
    c.execute("INSERT INTO shipments VALUES(?,?,?,?,?,?,?,?,?,1)", (
        sid, key, spec["cargo_type"], spec["origin"], spec["destination"], spec["lat"], spec["lon"],
        spec["carrier"], len(hist) - 1))
    c.executemany("INSERT INTO telemetry VALUES(?,?,?,?,1)", [(sid, i, ts(i), v) for i, v in enumerate(hist)])
    for branch in ("actioned", "untreated"):
        c.executemany("INSERT INTO future_telemetry VALUES(?,?,?,?,?)",
                      [(sid, branch, len(hist) + i, ts(len(hist) + i), v) for i, v in enumerate(spec[branch])])
    e = spec["equipment"]
    c.execute("INSERT INTO equipment VALUES(?,?,?,?,?,?,?,?)", (
        sid, e["unit_status"], e["compressor"], e["setpoint_c"], e["door_open"], e["sensor_status"],
        e["alarm_code"], e["last_service_days"]))


def seed_all():
    init_db()
    with conn_ctx() as c:
        for key, spec in build_scenarios().items():
            _seed_one(c, key, spec)
    log.info("seeded synthetic shipments")


def reset_scenario(key: str):
    init_db()
    with conn_ctx() as c:
        _seed_one(c, key, build_scenarios()[key])


def ensure_seeded():
    init_db()
    with conn_ctx() as c:
        n = c.execute("SELECT COUNT(*) FROM shipments").fetchone()[0]
    if n == 0:
        seed_all()


# ---------------- queries ----------------
def list_shipments() -> list[dict]:
    with conn_ctx() as c:
        return [dict(r) for r in c.execute("SELECT * FROM shipments ORDER BY shipment_id")]


def get_shipment(sid: str) -> dict | None:
    with conn_ctx() as c:
        r = c.execute("SELECT * FROM shipments WHERE shipment_id=?", (sid,)).fetchone()
        return dict(r) if r else None


def get_readings(sid: str, last_n: int | None = None) -> list[dict]:
    with conn_ctx() as c:
        rows = [dict(r) for r in c.execute("SELECT seq, ts, temp_c FROM telemetry WHERE shipment_id=? ORDER BY seq", (sid,))]
    return rows[-last_n:] if last_n else rows


def get_equipment(sid: str) -> dict | None:
    with conn_ctx() as c:
        r = c.execute("SELECT * FROM equipment WHERE shipment_id=?", (sid,)).fetchone()
        return dict(r) if r else None


def release_future(sid: str, branch: str) -> list[dict]:
    """Simulate time passing: move subsequent readings of the chosen branch into live telemetry."""
    with conn_ctx() as c:
        rows = c.execute("SELECT seq, ts, temp_c FROM future_telemetry WHERE shipment_id=? AND branch=? ORDER BY seq",
                         (sid, branch)).fetchall()
        for r in rows:
            c.execute("INSERT OR IGNORE INTO telemetry VALUES(?,?,?,?,1)", (sid, r["seq"], r["ts"], r["temp_c"]))
        if rows:
            c.execute("UPDATE shipments SET cursor_seq=? WHERE shipment_id=?", (rows[-1]["seq"], sid))
        c.execute("DELETE FROM future_telemetry WHERE shipment_id=?", (sid,))
        return [dict(r) for r in rows]


def apply_action_effect(sid: str, tool: str):
    """Simulated physical effect of an executed action on equipment state (POC only)."""
    with conn_ctx() as c:
        if tool == "notify_driver":
            c.execute("UPDATE equipment SET door_open=0 WHERE shipment_id=?", (sid,))
        if tool == "request_refrigeration_inspection":
            c.execute("UPDATE equipment SET sensor_status=CASE WHEN sensor_status='stuck' THEN 'ok' ELSE sensor_status END WHERE shipment_id=?", (sid,))


# ---------------- incidents / actions / events ----------------
def upsert_incident(incident_id, sid, event_type, severity, status, summary="") -> dict:
    """Idempotent: same incident_id returns the existing row (does not overwrite)."""
    with conn_ctx() as c:
        c.execute("INSERT OR IGNORE INTO incidents VALUES(?,?,?,?,?,?,?,?,?)",
                  (incident_id, sid, event_type, severity, status, "none", summary, now_iso(), now_iso()))
        return dict(c.execute("SELECT * FROM incidents WHERE incident_id=?", (incident_id,)).fetchone())


def update_incident(incident_id, **fields):
    if not fields:
        return
    fields["updated_at"] = now_iso()
    cols = ", ".join(f"{k}=?" for k in fields)
    with conn_ctx() as c:
        c.execute(f"UPDATE incidents SET {cols} WHERE incident_id=?", (*fields.values(), incident_id))


def get_incident(incident_id) -> dict | None:
    with conn_ctx() as c:
        r = c.execute("SELECT * FROM incidents WHERE incident_id=?", (incident_id,)).fetchone()
        return dict(r) if r else None


def list_incidents() -> list[dict]:
    with conn_ctx() as c:
        return [dict(r) for r in c.execute("SELECT * FROM incidents ORDER BY created_at DESC")]


def get_action(idem_key) -> dict | None:
    with conn_ctx() as c:
        r = c.execute("SELECT * FROM actions WHERE idem_key=?", (idem_key,)).fetchone()
        return dict(r) if r else None


def save_action(idem_key, incident_id, tool, args, result, status):
    with conn_ctx() as c:
        c.execute("INSERT OR REPLACE INTO actions VALUES(?,?,?,?,?,?,?)",
                  (idem_key, incident_id, tool, json.dumps(args), json.dumps(result), status, now_iso()))


def list_actions(incident_id=None) -> list[dict]:
    with conn_ctx() as c:
        q = "SELECT * FROM actions" + (" WHERE incident_id=?" if incident_id else "") + " ORDER BY ts"
        return [dict(r) for r in c.execute(q, (incident_id,) if incident_id else ())]


def log_event(thread_id, incident_id, node, kind, payload):
    with conn_ctx() as c:
        c.execute("INSERT INTO events(ts,thread_id,incident_id,node,kind,payload) VALUES(?,?,?,?,?,?)",
                  (now_iso(), thread_id, incident_id, node, kind, json.dumps(payload, default=str)))


def list_events(incident_id=None, limit=200) -> list[dict]:
    with conn_ctx() as c:
        q = "SELECT * FROM events" + (" WHERE incident_id=?" if incident_id else "") + " ORDER BY id DESC LIMIT ?"
        return [dict(r) for r in c.execute(q, (incident_id, limit) if incident_id else (limit,))]
